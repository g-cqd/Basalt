//! Bounds-checked reads. Every read of the input goes through here, so a truncated or hostile file is an
//! error value, never a panic or an out-of-bounds access.

use crate::Error;

/// A view of the input with checked, endian-explicit reads.
#[derive(Clone, Copy, Debug)]
pub struct Bytes<'a> {
    data: &'a [u8],
}

impl<'a> Bytes<'a> {
    /// Wraps `data`.
    #[must_use]
    pub fn new(data: &'a [u8]) -> Self {
        Self { data }
    }

    /// The whole input.
    #[must_use]
    pub fn as_slice(&self) -> &'a [u8] {
        self.data
    }

    /// The number of bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Whether there are no bytes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// `length` bytes at `offset`.
    ///
    /// # Errors
    /// [`Error::Truncated`] when the range leaves the input.
    pub fn slice(&self, offset: usize, length: usize, what: &'static str) -> Result<&'a [u8], Error> {
        let end = offset.checked_add(length).ok_or(Error::Truncated { what, offset, length })?;
        self.data.get(offset..end).ok_or(Error::Truncated { what, offset, length })
    }

    /// A sub-view of `length` bytes at `offset`.
    ///
    /// # Errors
    /// [`Error::Truncated`] when the range leaves the input.
    pub fn sub(&self, offset: usize, length: usize, what: &'static str) -> Result<Bytes<'a>, Error> {
        Ok(Bytes::new(self.slice(offset, length, what)?))
    }

    fn array<const N: usize>(&self, offset: usize, what: &'static str) -> Result<[u8; N], Error> {
        let bytes = self.slice(offset, N, what)?;
        let mut out = [0_u8; N];
        out.copy_from_slice(bytes);
        Ok(out)
    }

    /// A little-endian `u32`.
    ///
    /// # Errors
    /// [`Error::Truncated`].
    pub fn u32_le(&self, offset: usize, what: &'static str) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(self.array(offset, what)?))
    }

    /// A big-endian `u32`.
    ///
    /// # Errors
    /// [`Error::Truncated`].
    pub fn u32_be(&self, offset: usize, what: &'static str) -> Result<u32, Error> {
        Ok(u32::from_be_bytes(self.array(offset, what)?))
    }

    /// A little-endian `u64`.
    ///
    /// # Errors
    /// [`Error::Truncated`].
    pub fn u64_le(&self, offset: usize, what: &'static str) -> Result<u64, Error> {
        Ok(u64::from_le_bytes(self.array(offset, what)?))
    }

    /// A fixed-width, NUL-padded name such as a Mach-O segment or section name.
    ///
    /// # Errors
    /// [`Error::Truncated`], or [`Error::Malformed`] when the bytes are not UTF-8.
    pub fn fixed_name(&self, offset: usize, width: usize, what: &'static str) -> Result<String, Error> {
        let raw = self.slice(offset, width, what)?;
        let end = raw.iter().position(|&byte| byte == 0).unwrap_or(raw.len());
        let used = raw.get(..end).ok_or(Error::Malformed { what, detail: "name".into() })?;
        String::from_utf8(used.to_vec()).map_err(|_| Error::Malformed { what, detail: "name is not UTF-8".into() })
    }

    /// A NUL-terminated string starting at `offset`, borrowed from the input.
    ///
    /// # Errors
    /// [`Error::Truncated`] when no terminator is found, [`Error::Malformed`] when not UTF-8.
    pub fn c_str(&self, offset: usize, what: &'static str) -> Result<&'a str, Error> {
        let rest = self.data.get(offset..).ok_or(Error::Truncated { what, offset, length: 1 })?;
        let end =
            rest.iter().position(|&byte| byte == 0).ok_or(Error::Truncated { what, offset, length: rest.len() })?;
        let used = rest.get(..end).ok_or(Error::Truncated { what, offset, length: end })?;
        std::str::from_utf8(used).map_err(|_| Error::Malformed { what, detail: "string is not UTF-8".into() })
    }

    /// An owned copy of a NUL-terminated input string.
    ///
    /// # Errors
    /// The same truncation and UTF-8 errors as [`Self::c_str`].
    pub fn c_string(&self, offset: usize, what: &'static str) -> Result<String, Error> {
        self.c_str(offset, what).map(str::to_owned)
    }
}

/// `usize` from a `u32` or `u64` read out of a file, refusing what does not fit.
///
/// # Errors
/// [`Error::Malformed`] on a value wider than the address space.
pub fn to_usize(value: u64, what: &'static str) -> Result<usize, Error> {
    usize::try_from(value).map_err(|_| Error::Malformed { what, detail: format!("{value} does not fit") })
}
