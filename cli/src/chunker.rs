//! Sentence/clause chunking for chunk-level streaming.
//!
//! Chatterbox Turbo's conditional decoder decodes a whole token sequence in one
//! call, so v1 promises *chunk* streaming: the text is split into sentence-sized
//! pieces, each piece is generated and decoded, and the first audio event is
//! emitted as soon as the first chunk is finished.
//!
//! Attachment tags such as `[laugh]` must never be split, because they are single
//! added tokens in the pinned tokenizer.

const SENTENCE_END: &[char] = &['.', '!', '?', '\u{3002}', '\u{ff01}', '\u{ff1f}'];

/// Split `text` into chunks of at most `max_chars` characters.
///
/// * A chunk ends at a sentence terminator that is followed by whitespace or the
///   end of the text.
/// * Inside `[...]` (paralinguistic tag) no boundary is ever used.
/// * A segment longer than `max_chars` is cut back to its last whitespace (or,
///   without any whitespace, at `2 * max_chars`).
pub fn chunk(text: &str, max_chars: usize) -> Vec<String> {
    let max_chars = max_chars.max(16);
    let characters: Vec<char> = text.chars().collect();
    let mut chunks = Vec::new();
    let mut start = 0usize;
    let mut depth = 0usize;
    let mut index = 0usize;
    while index < characters.len() {
        let character = characters[index];
        if character == '[' {
            depth += 1;
        } else if character == ']' {
            depth = depth.saturating_sub(1);
        }
        let followed_by_space = characters
            .get(index + 1)
            .map(|next| next.is_whitespace())
            .unwrap_or(true);
        let span = index + 1 - start;
        let mut cut = None;
        if depth == 0 && followed_by_space && SENTENCE_END.contains(&character) {
            cut = Some(index + 1);
        } else if depth == 0 && span >= max_chars {
            cut = backtrack(&characters, start, index)
                .or_else(|| (index + 1 >= max_chars * 2).then_some(index + 1));
        }
        if let Some(boundary) = cut {
            push_chunk(&characters[start..boundary], &mut chunks);
            start = boundary;
            index = boundary.max(index + 1);
            continue;
        }
        index += 1;
    }
    if start < characters.len() {
        push_chunk(&characters[start..], &mut chunks);
    }
    chunks
}

/// Last whitespace strictly after `start` and at or before `index`.
fn backtrack(characters: &[char], start: usize, index: usize) -> Option<usize> {
    let mut cursor = index;
    while cursor > start + 1 {
        if characters[cursor - 1].is_whitespace() {
            return Some(cursor - 1);
        }
        cursor -= 1;
    }
    None
}

fn push_chunk(slice: &[char], chunks: &mut Vec<String>) {
    let text: String = slice.iter().collect();
    let trimmed = text.trim();
    if !trimmed.is_empty() {
        chunks.push(trimmed.to_string());
    }
}

#[cfg(test)]
mod tests {
    use super::chunk;

    #[test]
    fn splits_sentences_and_keeps_terminators() {
        assert_eq!(
            chunk("Hello there. How are you? Fine!", 400),
            vec!["Hello there.", "How are you?", "Fine!"]
        );
    }

    #[test]
    fn never_splits_inside_a_tag() {
        let text = "I cannot believe [laugh] that this happened.";
        assert_eq!(chunk(text, 400), vec![text]);
    }

    #[test]
    fn honours_the_size_limit_on_long_text() {
        let text = "one two three four five six seven eight nine ten eleven twelve";
        let chunks = chunk(text, 24);
        assert!(chunks.len() > 1, "{chunks:?}");
        for piece in &chunks {
            assert!(piece.chars().count() <= 24, "{piece:?} exceeds limit");
            assert!(!piece.starts_with(' ') && !piece.ends_with(' '));
        }
        let rejoined = chunks.join(" ");
        assert_eq!(rejoined.split_whitespace().collect::<Vec<_>>(),
                   text.split_whitespace().collect::<Vec<_>>());
    }

    #[test]
    fn blank_input_has_no_chunks() {
        assert!(chunk("   \n\t ", 64).is_empty());
    }

    #[test]
    fn dot_inside_a_number_is_not_a_boundary() {
        assert_eq!(chunk("Version 1.5 is out now.", 400), vec!["Version 1.5 is out now."]);
    }
}
