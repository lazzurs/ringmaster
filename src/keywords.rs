//! Choosing the profile by a spoken keyword (`keywords`,
//! `keyword_gestures` in `[profiles.<name>]`).
//!
//! The gesture picks a profile at the webhook, before anything is
//! transcribed. Once the worker has the transcript (authorisation codes
//! already stripped), a keyword said anywhere in it may switch the
//! recording to another profile, but only to a profile whose
//! `keyword_gestures` list the gesture it was made with: keywords never
//! widen what a gesture can do unless the config says so. On its own
//! `triggers` a profile's keywords count too, so they can keep a recording
//! where its gesture put it against a shorter keyword of another profile.
//!
//! Matching is on whole words: the transcript and the keywords are
//! lowercased, punctuation and spacing dropped and number words read as
//! digits (as for authorisation codes, `authcode::normalise`), and a
//! keyword matches a run of whole words. "note" does not match "notebook"
//! or "noted". A phrase never spans a sentence break (`.`, `!`, `?`, `;`,
//! `:`) or an authorisation-code marker. The longest keyword (in words)
//! wins; between keywords of the same length, the profile defined first in
//! the config file, then the keyword listed first. The transcript is not
//! changed: the model sees the keyword as part of what was said.

use crate::config::ProfileConfig;

/// A keyword that chose a profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Route<'a> {
    pub profile: &'a str,
    /// As written in the config.
    pub keyword: &'a str,
}

/// A keyword or phrase as the words it is matched by.
pub fn phrase(text: &str) -> Vec<String> {
    crate::authcode::normalise(text)
}

/// Characters that end a sentence for matching: a phrase never spans one.
fn breaks(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | ';' | ':' | '\n')
}

/// The transcript as sentences of normalised words, with authorisation
/// code markers (and `[redacted]`) taken out as sentence breaks, so a
/// marker's own words never match and no phrase spans one.
pub fn sentences(transcript: &str) -> Vec<Vec<String>> {
    let mut text = transcript.to_string();
    for m in crate::authcode::MARKERS
        .iter()
        .chain(std::iter::once(&crate::authcode::MARKER_REDACTED))
    {
        text = text.replace(m, ".");
    }
    text.split(breaks)
        .map(phrase)
        .filter(|s| !s.is_empty())
        .collect()
}

/// Whether `phrase` is a run of whole words in one of `sentences`.
pub fn said(sentences: &[Vec<String>], phrase: &[String]) -> bool {
    !phrase.is_empty()
        && sentences
            .iter()
            .any(|s| s.windows(phrase.len()).any(|w| w == phrase))
}

/// Whether a profile's keywords count for a recording made with `gesture`:
/// it lists the gesture in `keyword_gestures`, or the gesture is its own.
pub fn listens_on(profile: &ProfileConfig, gesture: &str) -> bool {
    profile.keyword_gestures.iter().any(|g| g == gesture)
        || profile.triggers.iter().any(|t| t == gesture)
}

/// The profile a keyword in `transcript` chooses for a recording made with
/// `gesture`, from `profiles` in config order. `None`: no keyword of a
/// profile that listens on this gesture was said, and the gesture decides.
/// The result may be the gesture's own profile (its keyword was the
/// longest), which changes nothing.
pub fn route<'a>(
    profiles: impl IntoIterator<Item = (&'a str, &'a ProfileConfig)>,
    gesture: &str,
    transcript: &str,
) -> Option<Route<'a>> {
    let sentences = sentences(transcript);
    if sentences.is_empty() {
        return None;
    }
    let mut best: Option<(usize, Route<'a>)> = None;
    for (name, p) in profiles {
        if p.keywords.is_empty() || !listens_on(p, gesture) {
            continue;
        }
        for k in &p.keywords {
            let words = phrase(k);
            // Strictly longer: on a tie the earlier one stays.
            if best.as_ref().is_none_or(|(n, _)| words.len() > *n) && said(&sentences, &words) {
                best = Some((
                    words.len(),
                    Route {
                        profile: name,
                        keyword: k,
                    },
                ));
            }
        }
    }
    best.map(|(_, r)| r)
}

#[cfg(test)]
mod tests {
    use crate::config::Config;

    /// Command on the command gesture, capture on the capture gesture;
    /// capture's keywords may act on the command gesture only.
    fn config(extra: &str) -> Config {
        Config::from_toml(&format!(
            r#"
[profiles.command]
triggers = ["double-click-hold"]
system_prompt = "c"
keywords = ["turn on", "switch off"]
{extra}

[profiles.capture]
triggers = ["single-click-hold"]
system_prompt = "n"
keywords = ["make a note", "jot down", "note that", "note", "add to my inbox"]
keyword_gestures = ["double-click-hold"]
"#
        ))
        .unwrap()
    }

    const COMMAND: &str = "double-click-hold";
    const CAPTURE: &str = "single-click-hold";

    fn routed<'a>(c: &'a Config, gesture: &str, text: &str) -> Option<(&'a str, &'a str)> {
        c.keyword_route(gesture, text)
            .map(|r| (r.profile, r.keyword))
    }

    #[test]
    fn a_keyword_anywhere_switches_on_a_listed_gesture() {
        let c = config("");
        assert_eq!(
            routed(
                &c,
                COMMAND,
                "Please make a note that the boiler needs a service."
            ),
            Some(("capture", "make a note"))
        );
        assert_eq!(
            routed(&c, COMMAND, "Could you jot down: buy stamps"),
            Some(("capture", "jot down"))
        );
        // At the very start and the very end too.
        assert_eq!(
            routed(&c, COMMAND, "Note that the bins go out on Tuesday"),
            Some(("capture", "note that"))
        );
        assert_eq!(
            routed(&c, COMMAND, "buy more coffee, add to my inbox"),
            Some(("capture", "add to my inbox"))
        );
    }

    #[test]
    fn keywords_match_whole_words_only() {
        let c = config("");
        for text in [
            "Open my notebook",
            "noted, thanks",
            "the notes app",
            "denote the change",
            "keynote at nine",
            "jotted down",
        ] {
            assert_eq!(routed(&c, COMMAND, text), None, "{text}");
        }
        // Case, punctuation and whisper's capitalisation do not matter.
        assert_eq!(routed(&c, COMMAND, "NOTE: milk"), Some(("capture", "note")));
        assert_eq!(
            routed(&c, COMMAND, "Note, milk!"),
            Some(("capture", "note"))
        );
        assert_eq!(
            routed(&c, COMMAND, "MAKE A NOTE"),
            Some(("capture", "make a note"))
        );
        assert_eq!(
            routed(&c, COMMAND, "make-a-note"),
            Some(("capture", "make a note"))
        );
    }

    #[test]
    fn curly_and_straight_apostrophes_match_alike() {
        let c = config("");
        let mut cfg = c.clone();
        cfg.profiles.get_mut("capture").unwrap().keywords = vec!["don't forget".into()];
        for text in ["Don't forget the milk", "Don\u{2019}t forget the milk"] {
            assert_eq!(
                routed(&cfg, COMMAND, text),
                Some(("capture", "don't forget")),
                "{text}"
            );
        }
        cfg.profiles.get_mut("capture").unwrap().keywords = vec!["don\u{2019}t forget".into()];
        assert!(routed(&cfg, COMMAND, "don't forget it").is_some());
    }

    #[test]
    fn a_phrase_never_spans_a_sentence_or_a_code_marker() {
        let c = config("");
        // "note. That" is not "note that"; "note" alone still matches.
        assert_eq!(
            routed(&c, COMMAND, "I left a note. That was it"),
            Some(("capture", "note"))
        );
        let mut cfg = c.clone();
        cfg.profiles.get_mut("capture").unwrap().keywords = vec!["make a note".into()];
        assert_eq!(routed(&cfg, COMMAND, "make a. note"), None);
        assert_eq!(
            routed(&cfg, COMMAND, "make a [authorisation code accepted] note"),
            None
        );
        // A marker's own words never match.
        cfg.profiles.get_mut("capture").unwrap().keywords = vec!["code accepted".into()];
        assert_eq!(
            routed(&cfg, COMMAND, "disarm it [authorisation code accepted]"),
            None
        );
        assert_eq!(routed(&cfg, COMMAND, "[redacted]"), None);
    }

    #[test]
    fn keywords_never_act_on_gestures_they_do_not_list() {
        let c = config("");
        // The command profile's keywords list no other gesture: a capture
        // recording that says "turn on" stays a capture.
        assert_eq!(
            routed(&c, CAPTURE, "remind me to turn on the heating"),
            None
        );
        // Unless configured.
        let c = config("keyword_gestures = [\"single-click-hold\"]");
        assert_eq!(
            routed(&c, CAPTURE, "remind me to turn on the heating"),
            Some(("command", "turn on"))
        );
        // A gesture neither profile has is never routed.
        assert_eq!(routed(&c, "triple-tap", "make a note"), None);
    }

    #[test]
    fn keywords_without_gestures_are_inert_elsewhere() {
        let mut c = config("");
        c.profiles
            .get_mut("capture")
            .unwrap()
            .keyword_gestures
            .clear();
        assert_eq!(routed(&c, COMMAND, "make a note that"), None);
        // On its own gesture a profile's keyword keeps the recording.
        assert_eq!(
            routed(&c, CAPTURE, "make a note"),
            Some(("capture", "make a note"))
        );
    }

    #[test]
    fn the_longest_keyword_wins_then_config_order() {
        // "make a note" (3 words) beats "turn on" (2), wherever each is.
        let c = config("");
        assert_eq!(
            routed(&c, COMMAND, "turn on the reminder and make a note"),
            Some(("capture", "make a note"))
        );
        // The gesture's own profile wins with a longer keyword.
        let c = config("");
        let mut cfg = c.clone();
        cfg.profiles.get_mut("command").unwrap().keywords = vec!["note that down for me".into()];
        assert_eq!(
            routed(&cfg, COMMAND, "please note that down for me"),
            Some(("command", "note that down for me"))
        );
        // Same length: the profile defined first in the file ("command"
        // above "capture", although "capture" sorts first).
        assert_eq!(
            routed(&c, COMMAND, "switch off the lamp and jot down a reminder"),
            Some(("command", "switch off"))
        );
        // Within a profile, the keyword listed first.
        assert_eq!(
            routed(&c, COMMAND, "note that I said jot down"),
            Some(("capture", "jot down"))
        );
    }

    #[test]
    fn config_order_is_the_files_not_the_names() {
        let c = config("");
        let names: Vec<&str> = c.profiles_in_order().iter().map(|(n, _)| *n).collect();
        assert_eq!(names, ["command", "capture"]);
    }

    #[test]
    fn empty_and_noise_transcripts_route_nowhere() {
        let c = config("");
        assert_eq!(routed(&c, COMMAND, ""), None);
        assert_eq!(routed(&c, COMMAND, " ... !"), None);
    }

    #[test]
    fn config_refuses_bad_keywords() {
        let base = |capture: &str| {
            Config::from_toml(&format!(
                "[profiles.command]\ntriggers = [\"a\"]\nsystem_prompt = \"c\"\nkeywords = [\"turn on\"]\n\
                 [profiles.capture]\ntriggers = [\"b\"]\nsystem_prompt = \"n\"\n{capture}\n"
            ))
        };
        assert!(base("keywords = [\"make a note\"]\nkeyword_gestures = [\"a\"]").is_ok());
        for (bad, why) in [
            ("keywords = [\" , \"]", "empty"),
            ("keywords = [\"Turn On!\"]", "used by profiles"),
            ("keywords = [\"note\", \"NOTE\"]", "twice"),
            ("keywords = [\"auth code\"]", "auth_codes.triggers"),
            ("keywords = [\"start over\"]", "new_request_phrases"),
            (
                "keywords = [\"x\"]\nkeyword_gestures = [\"\"]",
                "empty gestures",
            ),
            (
                "keywords = [\"x\"]\nkeyword_gestures = [\"schedule\"]",
                "not a recording",
            ),
            (
                "keywords = [\"x\"]\nkeyword_gestures = [\"brief:morning\"]",
                "not a recording",
            ),
            (
                "keywords = [\"x\"]\nkeyword_gestures = [\"test-event\"]",
                "not a recording",
            ),
            (
                "keywords = [\"x\"]\nkeyword_gestures = [\"c\"]",
                "no profile has the trigger",
            ),
        ] {
            let e = format!("{:#}", base(bad).unwrap_err());
            assert!(e.contains(why), "{bad}: {e}");
        }
    }
}
