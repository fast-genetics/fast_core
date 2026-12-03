// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The tokenizer of pandas' C parser (`tokenize_bytes`, `end_field`, `end_line`,
//! `parser_handle_eof`, `_tokenize_helper`, `parser_consume_rows` in `tokenizer.c`), ported
//! state for state for the options `read_csv` is given here: one delimiter character or
//! `delim_whitespace`, the double quote with `doublequote=True`, no comment, escape or
//! thousands character, `skip_blank_lines=True`, `on_bad_lines='error'`, no `skiprows`.
//!
//! The source is read in buffers of 262144 bytes (`DEFAULT_CHUNKSIZE`), as `cb_io` reads a
//! binary file; the buffers matter in one place: a line that starts with blanks (with a
//! delimiter other than whitespace) loses the blanks that lie in an earlier buffer.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum State {
    StartRecord,
    StartField,
    InField,
    InQuotedField,
    QuoteInQuotedField,
    EatCrnl,
    EatCrnlNop,
    EatWhitespace,
    WhitespaceLine,
    Finished,
}

pub(crate) const DEFAULT_CHUNKSIZE: usize = 256 * 1024;

pub(crate) struct Tokenizer<'a> {
    src: &'a [u8],
    next_read: usize,
    pub chunksize: usize,
    datapos: usize,
    datalen: usize,
    state: State,
    delim_ws: bool,
    delimiter: u8,
    // words: NUL-terminated tokens in `stream`
    stream: Vec<u8>,
    words: Vec<usize>,
    word_start: usize,
    pub line_start: Vec<usize>,
    pub line_fields: Vec<usize>,
    pub lines: usize,
    pub file_lines: u64,
    pub expected_fields: i64,
    pub header_end: u64,
    pub usecols: bool,
}

impl<'a> Tokenizer<'a> {
    pub fn new(src: &'a [u8], delim_ws: bool, delimiter: u8) -> Self {
        Tokenizer {
            src, next_read: 0, chunksize: DEFAULT_CHUNKSIZE, datapos: 0, datalen: 0, state: State::StartRecord,
            delim_ws, delimiter, stream: Vec::new(), words: Vec::new(), word_start: 0,
            line_start: vec![0], line_fields: vec![0], lines: 0, file_lines: 0,
            expected_fields: -1, header_end: 0, usecols: false,
        }
    }

    /// The token of line `r` (counted from the first line still held), field `col`; ""
    /// past the fields of the line (`COLITER_NEXT`).
    pub fn word(&self, r: usize, col: usize) -> &[u8] {
        let i = self.line_start[r] + col;
        if i >= self.line_start[r + 1] { return b""; }
        let s = &self.stream[self.words[i]..];
        match s.iter().position(|&c| c == 0) { Some(k) => &s[..k], None => s }
    }

    fn end_field(&mut self) {
        self.stream.push(0);
        self.words.push(self.word_start);
        self.line_fields[self.lines] += 1;
        self.word_start = self.stream.len();
    }

    fn end_line(&mut self) -> Result<(), String> {
        let mut ex_fields = self.expected_fields;
        let mut fields = self.line_fields[self.lines] as i64;
        if self.lines > 0 {
            ex_fields = if self.expected_fields >= 0 { self.expected_fields } else { self.line_fields[self.lines - 1] as i64 };
        }
        let lines = self.lines as u64;
        let he1 = self.header_end.wrapping_add(1);
        if !(lines <= he1) && fields > ex_fields && !self.usecols {
            self.file_lines += 1;
            return Err(format!("Expected {} fields in line {}, saw {}\n", ex_fields, self.file_lines, fields));
        }
        if lines >= he1 && fields < ex_fields {
            while fields < ex_fields {
                self.end_field();
                fields += 1;
            }
        }
        self.file_lines += 1;
        self.lines += 1;
        let ls = self.line_start[self.lines - 1] + fields as usize;
        self.line_start.push(ls);
        self.line_fields.push(0);
        Ok(())
    }

    #[inline]
    fn is_delim(&self, c: u8) -> bool { if self.delim_ws { c == b' ' || c == b'\t' } else { c == self.delimiter } }

    /// `tokenize_bytes`: Ok(()) at the end of the buffer or at the line limit (0 = none).
    fn tokenize_bytes(&mut self, line_limit: usize, start_lines: usize) -> Result<(), String> {
        let src = self.src;
        if self.file_lines == 0 && self.datalen >= self.datapos + 3 && src[self.datapos..self.datapos + 3] == [0xef, 0xbb, 0xbf] {
            self.datapos += 3;
        }
        let ws = self.delim_ws;
        let mut i = self.datapos as isize;
        let entry_pos = self.datapos as isize;
        let limit = |t: &Self| line_limit > 0 && t.lines == start_lines + line_limit;
        macro_rules! end_line_state {
            ($st:expr) => {{
                self.end_line()?;
                self.state = $st;
                if limit(self) { self.datapos = (i + 1) as usize; return Ok(()); }
            }};
        }
        while (i as usize) < self.datalen {
            let c = src[i as usize];
            let mut st = self.state;
            loop {
                match st {
                    State::WhitespaceLine => {
                        if c == b'\n' {
                            self.file_lines += 1;
                            self.state = State::StartRecord;
                        } else if c == b'\r' {
                            self.file_lines += 1;
                            self.state = State::EatCrnlNop;
                        } else if !ws {
                            if (c == b' ' || c == b'\t') && c != self.delimiter {
                            } else {
                                // back up to the start of the line, or of this call's data
                                loop {
                                    i -= 1;
                                    if !(i + 1 > entry_pos && src[(i + 1) as usize] != b'\n') { break; }
                                }
                                if src[(i + 1) as usize] == b'\n' { i += 1; }
                                self.state = State::StartField;
                            }
                        } else {
                            st = State::EatWhitespace;
                            continue;
                        }
                    }
                    State::EatWhitespace => {
                        if c == b'\n' {
                            end_line_state!(State::StartRecord);
                            self.state = State::StartRecord;
                        } else if c == b'\r' {
                            self.state = State::EatCrnl;
                        } else if !(c == b' ' || c == b'\t') {
                            self.state = State::StartField;
                            st = State::StartRecord;
                            continue;
                        }
                    }
                    State::StartRecord => {
                        if c == b'\n' {
                            self.file_lines += 1;
                        } else if c == b'\r' {
                            self.file_lines += 1;
                            self.state = State::EatCrnlNop;
                        } else if (c == b' ' || c == b'\t') && (ws || c != self.delimiter) {
                            self.state = State::WhitespaceLine;
                        } else {
                            self.state = State::StartField;
                            st = State::StartField;
                            continue;
                        }
                    }
                    State::StartField => {
                        if c == b'\n' {
                            self.end_field();
                            end_line_state!(State::StartRecord);
                        } else if c == b'\r' {
                            self.end_field();
                            self.state = State::EatCrnl;
                        } else if c == b'"' {
                            self.state = State::InQuotedField;
                        } else if self.is_delim(c) {
                            if ws { self.state = State::EatWhitespace; } else { self.end_field(); }
                        } else {
                            self.stream.push(c);
                            self.state = State::InField;
                        }
                    }
                    State::InField => {
                        if c == b'\n' {
                            self.end_field();
                            end_line_state!(State::StartRecord);
                        } else if c == b'\r' {
                            self.end_field();
                            self.state = State::EatCrnl;
                        } else if self.is_delim(c) {
                            self.end_field();
                            self.state = if ws { State::EatWhitespace } else { State::StartField };
                        } else {
                            self.stream.push(c);
                        }
                    }
                    State::InQuotedField => {
                        if c == b'"' { self.state = State::QuoteInQuotedField; } else { self.stream.push(c); }
                    }
                    State::QuoteInQuotedField => {
                        if c == b'"' {
                            self.stream.push(c);
                            self.state = State::InQuotedField;
                        } else if self.is_delim(c) {
                            self.end_field();
                            self.state = if ws { State::EatWhitespace } else { State::StartField };
                        } else if c == b'\n' {
                            self.end_field();
                            end_line_state!(State::StartRecord);
                        } else if c == b'\r' {
                            self.end_field();
                            self.state = State::EatCrnl;
                        } else {
                            self.stream.push(c);
                            self.state = State::InField;
                        }
                    }
                    State::EatCrnl => {
                        if c == b'\n' {
                            end_line_state!(State::StartRecord);
                        } else if self.is_delim(c) {
                            if ws {
                                end_line_state!(State::EatWhitespace);
                            } else {
                                self.end_line()?;
                                self.end_field();
                                self.state = State::StartField;
                                if limit(self) { self.datapos = (i + 1) as usize; return Ok(()); }
                            }
                        } else if ws {
                            i -= 1;
                            end_line_state!(State::StartRecord);
                        } else {
                            self.end_line()?;
                            self.state = State::StartRecord;
                            i -= 1;
                            if limit(self) { self.datapos = (i + 1) as usize; return Ok(()); }
                        }
                    }
                    State::EatCrnlNop => {
                        self.state = State::StartRecord;
                        if c != b'\n' && !self.is_delim(c) { i -= 1; }
                    }
                    State::Finished => {}
                }
                break;
            }
            i += 1;
        }
        self.datapos = i as usize;
        Ok(())
    }

    fn handle_eof(&mut self) -> Result<(), String> {
        match self.state {
            State::StartRecord | State::WhitespaceLine | State::EatCrnlNop => return Ok(()),
            State::InQuotedField => return Err(format!("EOF inside string starting at row {}", self.file_lines)),
            State::InField | State::StartField | State::QuoteInQuotedField => self.end_field(),
            _ => {}
        }
        self.end_line()
    }

    /// `_tokenize_helper`: tokenize `nrows` more lines, or all (`None`). The error text is
    /// the C parser's `error_msg`.
    pub fn tokenize(&mut self, nrows: Option<usize>) -> Result<(), String> {
        if self.state == State::Finished { return Ok(()); }
        let start_lines = self.lines;
        loop {
            if let Some(n) = nrows {
                if self.lines - start_lines >= n { break; }
            }
            if self.datapos == self.datalen {
                let take = self.chunksize.min(self.src.len() - self.next_read);
                if take == 0 {
                    let r = self.handle_eof();
                    self.state = State::Finished;
                    r?;
                    break;
                }
                self.datapos = self.next_read;
                self.datalen = self.next_read + take;
                self.next_read += take;
            }
            self.tokenize_bytes(nrows.unwrap_or(0), start_lines)?;
        }
        Ok(())
    }

    /// `parser_consume_rows`.
    pub fn consume_rows(&mut self, nrows: usize) {
        let nrows = nrows.min(self.lines);
        if nrows == 0 { return; }
        let word_deletions = self.line_start[nrows - 1] + self.line_fields[nrows - 1];
        let char_count = if word_deletions >= 1 {
            let w = self.words[word_deletions - 1];
            let len = self.stream[w..].iter().position(|&c| c == 0).unwrap();
            w + len + 1
        } else { 0 };
        self.stream.drain(..char_count.min(self.stream.len()));
        self.words.drain(..word_deletions);
        for w in self.words.iter_mut() { *w -= char_count; }
        self.word_start -= char_count;
        self.line_start.drain(..nrows);
        self.line_fields.drain(..nrows);
        for l in self.line_start.iter_mut() { *l -= word_deletions; }
        self.lines -= nrows;
    }
}
