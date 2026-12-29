// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::iter::Peekable;
use std::ops::Range;
use std::sync::LazyLock;

use chrono::{FixedOffset, NaiveDate, NaiveTime};
use regex::{Match, Matches, Regex};

use nemo_relay_plugin_host::PluginError;

use super::builtin::mask_text;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum BuiltinDetector {
    Email,
    Phone,
    ApiKey,
    IpAddress,
    Ipv6,
    Url,
    Uuid,
    BearerToken,
    Jwt,
    CreditCard,
    AwsAccessKeyId,
    AwsSecretAccessKey,
    GcpApiKey,
    AzureStorageAccountKey,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BuiltinDetectorCategory {
    CommonPii,
    StructuredSecret,
    CloudCredential,
}

#[derive(Clone, Copy)]
struct BuiltinDetectorSpec {
    detector: BuiltinDetector,
    name: &'static str,
    category: BuiltinDetectorCategory,
    regex_pattern: &'static str,
}

const BUILTIN_DETECTOR_SPECS: &[BuiltinDetectorSpec] = &[
    BuiltinDetectorSpec {
        detector: BuiltinDetector::Email,
        name: "email",
        category: BuiltinDetectorCategory::CommonPii,
        regex_pattern: r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    },
    BuiltinDetectorSpec {
        detector: BuiltinDetector::Phone,
        name: "phone",
        category: BuiltinDetectorCategory::CommonPii,
        regex_pattern: r"\+?[0-9][0-9()\-\s]{6,}[0-9]",
    },
    BuiltinDetectorSpec {
        detector: BuiltinDetector::ApiKey,
        name: "api_key",
        category: BuiltinDetectorCategory::StructuredSecret,
        regex_pattern: r"\b(?:sk|rk|pk|ak|nvapi)-[A-Za-z0-9_-]{8,}",
    },
    BuiltinDetectorSpec {
        detector: BuiltinDetector::IpAddress,
        name: "ip_address",
        category: BuiltinDetectorCategory::CommonPii,
        regex_pattern: r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
    },
    BuiltinDetectorSpec {
        detector: BuiltinDetector::Ipv6,
        name: "ipv6",
        category: BuiltinDetectorCategory::CommonPii,
        // Leftmost-first matching needs the alternatives with more groups after `::` first.
        // Addresses with an embedded IPv4 tail, such as `::ffff:192.0.2.1`, must come before
        // the forms that would stop at the first octet.
        // Keep the existing captures for full addresses and addresses ending in `::`.
        // The half boundaries keep `::` in code such as `std::collections` from matching.
        // They are ASCII-only so an address next to text without spaces still matches.
        regex_pattern: r"(?x)
            (?-u:\b{start-half})
            (?:
                (?:
                    (?:[A-Fa-f0-9]{1,4}:){6}
                    | (?:(?:[A-Fa-f0-9]{1,4}:){1,5}|:):(?:[A-Fa-f0-9]{1,4}:){0,5}
                )(?:\d{1,3}\.){3}\d{1,3}
                | ([A-Fa-f0-9]{1,4}:){7}[A-Fa-f0-9]{1,4}
                | [A-Fa-f0-9]{1,4}:(?::[A-Fa-f0-9]{1,4}){1,6}
                | (?:[A-Fa-f0-9]{1,4}:){1,2}(?::[A-Fa-f0-9]{1,4}){1,5}
                | (?:[A-Fa-f0-9]{1,4}:){1,3}(?::[A-Fa-f0-9]{1,4}){1,4}
                | (?:[A-Fa-f0-9]{1,4}:){1,4}(?::[A-Fa-f0-9]{1,4}){1,3}
                | (?:[A-Fa-f0-9]{1,4}:){1,5}(?::[A-Fa-f0-9]{1,4}){1,2}
                | (?:[A-Fa-f0-9]{1,4}:){1,6}:[A-Fa-f0-9]{1,4}
                | ([A-Fa-f0-9]{1,4}:){1,7}:
                | :(?:(?::[A-Fa-f0-9]{1,4}){1,7}|:)
            )
            (?-u:\b{end-half})",
    },
    BuiltinDetectorSpec {
        detector: BuiltinDetector::Url,
        name: "url",
        category: BuiltinDetectorCategory::CommonPii,
        // At least one character after `://`, and never end on sentence punctuation or a
        // quote. A trailing `)` stays in the candidate so `url_match_len` can check it.
        regex_pattern: r#"https?://[^\s"<>](?:[^\s"<>]*[^\s"<>.,;:!?'])?"#,
    },
    BuiltinDetectorSpec {
        detector: BuiltinDetector::Uuid,
        name: "uuid",
        category: BuiltinDetectorCategory::StructuredSecret,
        regex_pattern: r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-8][0-9a-fA-F]{3}-[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}\b",
    },
    BuiltinDetectorSpec {
        detector: BuiltinDetector::BearerToken,
        name: "bearer_token",
        category: BuiltinDetectorCategory::StructuredSecret,
        regex_pattern: r"(?i)\bBearer\s+[A-Za-z0-9._~+/\-]{12,}={0,2}\b{end-half}",
    },
    BuiltinDetectorSpec {
        detector: BuiltinDetector::Jwt,
        name: "jwt",
        category: BuiltinDetectorCategory::StructuredSecret,
        regex_pattern: r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b{end-half}",
    },
    BuiltinDetectorSpec {
        detector: BuiltinDetector::CreditCard,
        name: "credit_card",
        category: BuiltinDetectorCategory::StructuredSecret,
        // Keep the entire run together. Overlapping cards can cross the 19-digit
        // boundary, so luhn_card_spans applies the length limit per candidate.
        regex_pattern: r"\b\d(?:[ -]?\d){12,}\b",
    },
    BuiltinDetectorSpec {
        detector: BuiltinDetector::AwsAccessKeyId,
        name: "aws_access_key_id",
        category: BuiltinDetectorCategory::CloudCredential,
        regex_pattern: r"\b(?:A3T[A-Z0-9]|AKIA|ASIA|ABIA|ACCA|AGPA|AIDA|AIPA|ANPA|ANVA|APKA|AROA|AUSA)[A-Z0-9]{16}\b",
    },
    BuiltinDetectorSpec {
        detector: BuiltinDetector::AwsSecretAccessKey,
        name: "aws_secret_access_key",
        category: BuiltinDetectorCategory::CloudCredential,
        // `+`, `/` and `=` are not word characters, so a plain `\b` fails when
        // a key starts or ends with one of them. Half boundaries only check
        // the outer side.
        regex_pattern: r"\b{start-half}[A-Za-z0-9/+=]{40}\b{end-half}",
    },
    BuiltinDetectorSpec {
        detector: BuiltinDetector::GcpApiKey,
        name: "gcp_api_key",
        category: BuiltinDetectorCategory::CloudCredential,
        regex_pattern: r"\bAIza[0-9A-Za-z\-_]{35}\b{end-half}",
    },
    BuiltinDetectorSpec {
        detector: BuiltinDetector::AzureStorageAccountKey,
        name: "azure_storage_account_key",
        category: BuiltinDetectorCategory::CloudCredential,
        regex_pattern: r"\b{start-half}[A-Za-z0-9+/]{86}==",
    },
];

/// Returns where a `url` match ends once a trailing `)` without a matching `(` is left out.
///
/// The `url` pattern already stops before trailing sentence punctuation and quotes. A `)` is
/// legal in a URL, as in `/wiki/Rust_(programming_language)`, but in prose and Markdown an
/// unmatched one usually closes the text around the link. One left-to-right pass keeps every
/// byte up to the last one that is neither punctuation nor an unmatched `)`, so punctuation
/// that came before a trimmed `)` is trimmed too. The first character after `://` always stays.
pub(super) fn url_match_len(url: &str) -> usize {
    let Some(rest) = url.find("://").map(|index| index + 3) else {
        return url.len();
    };
    let mut end = rest + url[rest..].chars().next().map_or(0, char::len_utf8);
    let mut open = 0usize;
    for (index, byte) in url.bytes().enumerate().skip(rest) {
        let keep = match byte {
            b'.' | b',' | b';' | b':' | b'!' | b'?' | b'\'' => false,
            b'(' => {
                open += 1;
                true
            }
            b')' if open > 0 => {
                open -= 1;
                true
            }
            b')' => false,
            _ => true,
        };
        if keep {
            end = end.max(index + 1);
        }
    }
    end
}

/// Returns whether the digits in `text` pass the Luhn checksum used by payment card numbers.
///
/// Non-digit characters, such as the spaces and dashes allowed by the `credit_card`
/// pattern, are ignored.
fn passes_luhn(text: &str) -> bool {
    let mut sum = 0;
    let mut digits = 0;
    for digit in text.chars().rev().filter_map(|ch| ch.to_digit(10)) {
        sum += if digits % 2 == 1 {
            let doubled = digit * 2;
            if doubled > 9 { doubled - 9 } else { doubled }
        } else {
            digit
        };
        digits += 1;
    }
    digits > 0 && sum % 10 == 0
}

/// Find cards starting at every digit group, merging overlaps before replacement.
/// The regex supplies whole groups separated by a single space or dash.
pub(super) fn luhn_card_spans(matched: &str) -> Vec<Range<usize>> {
    let mut spans: Vec<Range<usize>> = Vec::new();
    let mut start = 0;
    for first in matched.split([' ', '-']) {
        let mut digits = 0;
        let mut end = start;
        for group in matched[start..].split([' ', '-']) {
            digits += group.chars().count();
            if digits > 19 {
                break;
            }
            end += group.len();
            let candidate = &matched[start..end];
            // Preserve pattern-only detection for non-ASCII decimal digits.
            if digits >= 13 && (!candidate.is_ascii() || passes_luhn(candidate)) {
                if let Some(last) = spans.last_mut().filter(|last| start < last.end) {
                    last.end = last.end.max(end);
                } else {
                    spans.push(start..end);
                }
            }
            end += 1; // Skip the separator before the next group.
        }
        start += first.len() + 1;
    }
    spans
}

// Locate ISO-style candidates before checking their calendar and time values.
static PHONE_TIMESTAMP_CANDIDATE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?x)
        \b (?<date>[0-9]{4}-[0-9]{2}-[0-9]{2})
        [Tt\x20] (?<time>[0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:[.,](?<fraction>[0-9]+))?)?)
        (?<offset>[Zz]|[+-][0-9]{2}:?[0-9]{2})?
        \b",
    )
    .expect("ISO-style timestamp candidate pattern must compile")
});

pub(super) fn phone_timestamp_spans<'a>(
    text: &'a str,
    phone_regex: &'a Regex,
) -> impl Iterator<Item = Range<usize>> + 'a {
    let mut phone_matches = phone_regex.find_iter(text).peekable();
    let mut last_preserved_end = 0;

    PHONE_TIMESTAMP_CANDIDATE
        .captures_iter(text)
        .filter_map(move |candidate| {
            let span = candidate.get(0)?;
            let date = candidate.name("date")?;
            let time = candidate.name("time")?.as_str();
            let bytes = text.as_bytes();
            let before = &bytes[..span.start()];
            let after = &bytes[span.end()..];
            // Attached signs and numeric groups are evidence of a phone.
            if matches!(before, [.., b'+'] | [.., b'0'..=b'9', b'-']) {
                return None;
            }
            NaiveDate::parse_from_str(date.as_str(), "%Y-%m-%d").ok()?;
            let clock = time.split_once(['.', ',']).map_or(time, |(clock, _)| clock);
            let format = if clock.len() == 5 {
                "%H:%M"
            } else {
                "%H:%M:%S"
            };
            NaiveTime::parse_from_str(clock, format).ok()?;

            if let Some(matched) = phone_match_ending_after(&mut phone_matches, date.start())
                .filter(|matched| matched.start() < date.end())
            {
                let start = matched.start().max(last_preserved_end);
                if let Some(prefix) = text.get(start..date.start())
                    && is_phone_fragment(prefix, phone_regex)
                {
                    return None;
                }
            }

            let mut end = span.end();
            if let Some(offset) = candidate.name("offset") {
                let zone = offset.as_str();
                if !zone.eq_ignore_ascii_case("Z") {
                    zone.parse::<FixedOffset>().ok()?;
                    if zone.len() == 5 && continues_phone_run(&text[end..]) {
                        // A compact offset followed by a numeric group can be
                        // the beginning of a phone. Keep it searchable.
                        let offset_and_tail = &text[offset.start()..];
                        let phone_start = usize::from(zone.starts_with('-'));
                        let phone = phone_regex.find(offset_and_tail)?;
                        if phone.start() != phone_start {
                            return None;
                        }
                        end = offset.start();
                    }
                }
            }
            if let Some(fraction) = candidate.name("fraction")
                && phone_match_ending_after(&mut phone_matches, fraction.start())
                    .is_some_and(|matched| matched.start() < fraction.end())
            {
                // A decimal separator can also precede a phone number.
                end = fraction.start();
            }
            if end == span.end() && matches!(after, [b'-', b'0'..=b'9', ..]) {
                return None;
            }
            if let Some(matched) = phone_match_ending_after(&mut phone_matches, end)
                .filter(|matched| matched.start() < end)
                && is_phone_fragment(&text[end..matched.end()], phone_regex)
            {
                // A short local number can match only with digits that belong
                // to the timestamp. Keep the original run searchable.
                return None;
            }

            last_preserved_end = end;
            Some(span.start()..end)
        })
}

fn phone_match_ending_after<'a>(
    matches: &mut Peekable<Matches<'_, 'a>>,
    boundary: usize,
) -> Option<Match<'a>> {
    while matches
        .peek()
        .is_some_and(|matched| matched.end() <= boundary)
    {
        matches.next();
    }
    matches.peek().copied()
}

fn is_phone_fragment(text: &str, phone_regex: &Regex) -> bool {
    // Separators alone can make a short group satisfy the regex's length
    // rule. Require at least seven digits before splitting the run.
    let digits = text.bytes().filter(u8::is_ascii_digit).take(7).count();
    digits > 0 && (digits < 7 || !phone_regex.is_match(text))
}

fn continues_phone_run(text: &str) -> bool {
    text.trim_start_matches(|ch: char| ch.is_whitespace() || matches!(ch, '(' | ')' | '-'))
        .starts_with(|ch: char| ch.is_ascii_digit())
}

impl BuiltinDetector {
    pub(super) fn parse(value: &str) -> Result<Self, PluginError> {
        BUILTIN_DETECTOR_SPECS
            .iter()
            .find(|spec| spec.name == value)
            .map(|spec| spec.detector)
            .ok_or_else(|| {
                PluginError::InvalidConfig(format!("unsupported builtin.detector '{value}'"))
            })
    }

    fn spec(self) -> &'static BuiltinDetectorSpec {
        BUILTIN_DETECTOR_SPECS
            .iter()
            .find(|spec| spec.detector == self)
            .expect("every builtin detector must have a metadata spec")
    }

    pub(super) fn regex_pattern(self) -> &'static str {
        self.spec().regex_pattern
    }

    pub(super) fn default_mask(self, text: &str, mask_char: &str) -> String {
        match self {
            Self::Email => mask_email(text, mask_char),
            Self::Phone => mask_phone(text, mask_char),
            Self::ApiKey => mask_api_key(text, mask_char),
            Self::IpAddress => mask_ip_address(text, mask_char),
            Self::Ipv6 => mask_ipv6(text, mask_char),
            Self::Url => mask_url(text, mask_char),
            Self::Uuid => mask_text(text, mask_char, 0, 4),
            Self::BearerToken => mask_bearer_token(text, mask_char),
            Self::Jwt => mask_jwt(text, mask_char),
            Self::CreditCard => mask_credit_card(text, mask_char),
            Self::AwsAccessKeyId => mask_text(text, mask_char, 4, 4),
            Self::AwsSecretAccessKey => mask_text(text, mask_char, 0, 4),
            Self::GcpApiKey => mask_text(text, mask_char, 6, 4),
            Self::AzureStorageAccountKey => mask_text(text, mask_char, 0, 4),
        }
    }
}

pub(super) fn detector_regex_pattern(detector: &str) -> Option<&'static str> {
    BuiltinDetector::parse(detector)
        .ok()
        .map(BuiltinDetector::regex_pattern)
}

fn supported_detector_names_for_category(
    category: BuiltinDetectorCategory,
) -> impl Iterator<Item = &'static str> {
    BUILTIN_DETECTOR_SPECS
        .iter()
        .filter(move |spec| spec.category == category)
        .map(|spec| spec.name)
}

pub(super) fn supported_detector_summary() -> String {
    let common = supported_detector_names_for_category(BuiltinDetectorCategory::CommonPii)
        .collect::<Vec<_>>()
        .join(", ");
    let structured =
        supported_detector_names_for_category(BuiltinDetectorCategory::StructuredSecret)
            .collect::<Vec<_>>()
            .join(", ");
    let cloud = supported_detector_names_for_category(BuiltinDetectorCategory::CloudCredential)
        .collect::<Vec<_>>()
        .join(", ");
    format!("common PII: {common}; structured secrets: {structured}; cloud credentials: {cloud}")
}

fn mask_email(text: &str, mask_char: &str) -> String {
    let Some((local, domain)) = text.split_once('@') else {
        return mask_text(text, mask_char, 0, 0);
    };

    let local_chars: Vec<char> = local.chars().collect();
    if local_chars.len() <= 1 {
        return text.to_string();
    }

    let mut output = String::new();
    output.push(local_chars[0]);
    for _ in 1..local_chars.len() {
        output.push_str(mask_char);
    }
    output.push('@');
    output.push_str(domain);
    output
}

fn mask_phone(text: &str, mask_char: &str) -> String {
    let total_digits = text.chars().filter(|ch| ch.is_ascii_digit()).count();
    if total_digits <= 4 {
        return text.to_string();
    }

    let mut masked_digits_remaining = total_digits - 4;
    let mut output = String::with_capacity(text.len());
    for ch in text.chars() {
        if ch.is_ascii_digit() {
            if masked_digits_remaining > 0 {
                output.push_str(mask_char);
                masked_digits_remaining -= 1;
            } else {
                output.push(ch);
            }
        } else {
            output.push(ch);
        }
    }
    output
}

fn mask_api_key(text: &str, mask_char: &str) -> String {
    let prefix = text.find('-').map_or(0, |idx| idx + 1);
    mask_text(text, mask_char, prefix, 4)
}

fn mask_ip_address(text: &str, mask_char: &str) -> String {
    let mut octets = text
        .split('.')
        .map(std::borrow::ToOwned::to_owned)
        .collect::<Vec<_>>();
    if octets.len() != 4 {
        return mask_text(text, mask_char, 0, 0);
    }

    for octet in octets.iter_mut().take(3) {
        *octet = mask_char.repeat(3);
    }
    octets.join(".")
}

fn mask_ipv6(text: &str, mask_char: &str) -> String {
    let mut segments = text
        .split(':')
        .map(std::borrow::ToOwned::to_owned)
        .collect::<Vec<_>>();
    if segments.len() < 3 {
        return mask_text(text, mask_char, 0, 0);
    }

    let visible_tail_start = segments.len().saturating_sub(1);
    for segment in segments.iter_mut().take(visible_tail_start) {
        if !segment.is_empty() {
            *segment = mask_char.repeat(4);
        }
    }
    if let Some(tail) = segments.last_mut()
        && tail.contains('.')
    {
        *tail = mask_ip_address(tail, mask_char);
    }
    segments.join(":")
}

fn mask_url(text: &str, mask_char: &str) -> String {
    let Some(scheme_idx) = text.find("://") else {
        return mask_text(text, mask_char, 0, 0);
    };
    let prefix_end = scheme_idx + 3;
    let remainder = &text[prefix_end..];
    let (authority, has_suffix) = remainder
        .find(['/', '\\', '?', '#'])
        .map_or((remainder, false), |suffix_idx| {
            (&remainder[..suffix_idx], true)
        });
    let host = authority
        .rsplit_once('@')
        .map_or(authority, |(_, host)| host);
    if host.is_empty() {
        return mask_text(text, mask_char, 0, 0);
    };

    let mut output = String::with_capacity(text.len());
    output.push_str(&text[..prefix_end]);
    output.push_str(host);
    if has_suffix {
        output.push('/');
        output.push_str(mask_char);
    }
    output
}

fn mask_bearer_token(text: &str, mask_char: &str) -> String {
    let Some((scheme, token)) = text.split_once(char::is_whitespace) else {
        return mask_text(text, mask_char, 0, 4);
    };
    let trimmed = token.trim_start();
    if trimmed.is_empty() {
        return text.to_string();
    }

    let mut output = String::new();
    output.push_str(scheme);
    output.push(' ');
    output.push_str(&mask_text(trimmed, mask_char, 0, 4));
    output
}

fn mask_jwt(text: &str, mask_char: &str) -> String {
    let parts = text.split('.').collect::<Vec<_>>();
    if parts.len() != 3 {
        return mask_text(text, mask_char, 0, 6);
    }

    format!(
        "{}.{}.{}",
        parts[0],
        mask_text(parts[1], mask_char, 0, 0),
        mask_text(parts[2], mask_char, 0, 6)
    )
}

fn mask_credit_card(text: &str, mask_char: &str) -> String {
    let total_digits = text.chars().filter(|ch| ch.is_numeric()).count();
    if total_digits <= 4 {
        return text.to_string();
    }

    let mut masked_digits_remaining = total_digits - 4;
    let mut output = String::with_capacity(text.len());
    for ch in text.chars() {
        if ch.is_numeric() {
            if masked_digits_remaining > 0 {
                output.push_str(mask_char);
                masked_digits_remaining -= 1;
            } else {
                output.push(ch);
            }
        } else {
            output.push(ch);
        }
    }
    output
}
