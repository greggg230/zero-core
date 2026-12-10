//! A job's content-addressed assets (docs/az.md 85): the files its spec names by content (`sha256:<hex>`), put into
//! the process's store (`zero_search::assets`) before any game is made.
//!
//! * **From a reference set** ([`load_reference`]): a network's `reference.npz` (`selftest`) may hold arrays
//!   `asset_<64 lowercase hex>` (dtype `|u1`, one dimension): each one's bytes must hash to its name, else the job
//!   fails (fatal: a signed file that is not what it says). A served self-play job loads its `reference`, an eval job
//!   every model's; the zero-farm definition signs the reference set's sha256, so the assets are signed with it (no
//!   protocol change). A reference set without such arrays adds nothing.
//! * **From files** ([`load_files`]): `--asset FILE` on the command line (`selfplay`, `eval`, `check-config`,
//!   `driver-cfg`): a file's bytes under their own sha256 - the gates' and the trainer's checks.
use std::path::Path;

/// The name prefix of an asset array in a reference set.
pub const KEY: &str = "asset_";

/// The assets of the reference set at `path` put into the store -> their sha256s (sorted). An `asset_` array that is
/// not a byte vector, or whose bytes are not its name's sha256, is an error (nothing of the file stored after it).
pub fn load_reference(path: &Path) -> Result<Vec<String>, String> {
    let z = crate::npz::read_npz(path).map_err(|e| format!("reference {}: {e}", path.display()))?;
    let mut out = Vec::new();
    for (k, a) in z {
        let Some(sha) = k.strip_prefix(KEY) else { continue };
        if a.descr != "|u1" || a.shape.len() != 1 {
            return Err(format!("reference {}: {k}: an asset is a byte vector (|u1, one dimension), not {} {:?}", path.display(), a.descr, a.shape));
        }
        zero_search::assets::put_checked(sha, a.data).map_err(|e| format!("reference {}: {e}", path.display()))?;
        out.push(sha.to_string());
    }
    Ok(out)
}

/// The files `paths` put into the store under their own sha256s -> the sha256s, in order.
pub fn load_files(paths: &[&str]) -> Result<Vec<String>, String> {
    paths.iter().map(|p| std::fs::read(p).map(zero_search::assets::put).map_err(|e| format!("--asset {p}: {e}"))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stored (method 0) zip of .npy arrays (numpy's savez layout) - enough for read_npz.
    fn npz(entries: &[(&str, &str, Vec<usize>, Vec<u8>)]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cd = Vec::new();
        for (name, descr, shape, data) in entries {
            let shp = match shape.len() {
                1 => format!("({},)", shape[0]),
                _ => format!("({})", shape.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ")),
            };
            let mut hdr = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shp}, }}");
            while (10 + hdr.len() + 1) % 64 != 0 {
                hdr.push(' ');
            }
            hdr.push('\n');
            let mut npy = b"\x93NUMPY\x01\x00".to_vec();
            npy.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
            npy.extend_from_slice(hdr.as_bytes());
            npy.extend_from_slice(data);
            let fname = format!("{name}.npy");
            let off = out.len() as u32;
            let crc = crc32fast::hash(&npy);
            let local = |sig: u32, v: &mut Vec<u8>| {
                v.extend_from_slice(&sig.to_le_bytes());
            };
            local(0x0403_4b50, &mut out);
            out.extend_from_slice(&[20, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            out.extend_from_slice(&crc.to_le_bytes());
            out.extend_from_slice(&(npy.len() as u32).to_le_bytes());
            out.extend_from_slice(&(npy.len() as u32).to_le_bytes());
            out.extend_from_slice(&(fname.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(fname.as_bytes());
            out.extend_from_slice(&npy);
            local(0x0201_4b50, &mut cd);
            cd.extend_from_slice(&[20, 0, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            cd.extend_from_slice(&crc.to_le_bytes());
            cd.extend_from_slice(&(npy.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(npy.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(fname.len() as u16).to_le_bytes());
            cd.extend_from_slice(&[0; 12]);
            cd.extend_from_slice(&off.to_le_bytes());
            cd.extend_from_slice(fname.as_bytes());
        }
        let cd_off = out.len() as u32;
        let n = entries.len() as u16;
        out.extend_from_slice(&cd);
        out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        out.extend_from_slice(&[0, 0, 0, 0]);
        out.extend_from_slice(&n.to_le_bytes());
        out.extend_from_slice(&n.to_le_bytes());
        out.extend_from_slice(&(cd.len() as u32).to_le_bytes());
        out.extend_from_slice(&cd_off.to_le_bytes());
        out.extend_from_slice(&[0, 0]);
        out
    }

    #[test]
    fn a_reference_sets_assets_are_checked_and_stored() {
        let d = std::env::temp_dir().join(format!("zw-assets-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let body = b"{\"an\": \"evaluator\"}".to_vec();
        let sha = zero_search::assets::sha256_hex(&body);
        let good = d.join("good.npz");
        std::fs::write(&good, npz(&[("meta", "<U1", vec![], vec![0x41, 0, 0, 0]), (&format!("asset_{sha}"), "|u1", vec![body.len()], body.clone())])).unwrap();
        assert_eq!(load_reference(&good).unwrap(), vec![sha.clone()]);
        assert_eq!(&**zero_search::assets::resolve(&zero_search::assets::address(&sha)).unwrap(), &body[..]);
        // bytes that are not their name's sha256: refused, not stored
        let other = zero_search::assets::sha256_hex(b"something else");
        let bad = d.join("bad.npz");
        std::fs::write(&bad, npz(&[(&format!("asset_{other}"), "|u1", vec![body.len()], body.clone())])).unwrap();
        assert!(load_reference(&bad).unwrap_err().contains("another sha256"));
        assert!(zero_search::assets::get(&other).is_none());
        // not a byte vector
        let wrong = d.join("wrong.npz");
        std::fs::write(&wrong, npz(&[(&format!("asset_{sha}"), "<i4", vec![1], vec![0; 4])])).unwrap();
        assert!(load_reference(&wrong).unwrap_err().contains("byte vector"));
        // a reference without assets: nothing
        let none = d.join("none.npz");
        std::fs::write(&none, npz(&[("meta", "<U1", vec![], vec![0x41, 0, 0, 0])])).unwrap();
        assert!(load_reference(&none).unwrap().is_empty());
        // files
        let f = d.join("x.json");
        std::fs::write(&f, b"file bytes").unwrap();
        assert_eq!(load_files(&[f.to_str().unwrap()]).unwrap(), vec![zero_search::assets::sha256_hex(b"file bytes")]);
        assert!(load_files(&[d.join("missing").to_str().unwrap()]).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }
}
