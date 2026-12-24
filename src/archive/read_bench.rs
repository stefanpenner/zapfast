//! How long the reads behind one long chat take on an encrypted archive, and
//! the test that the info panel's index lists what reading every row did.
//!
//! The benchmark is ignored, so it never runs with the suite. Run it alone:
//!
//! ```sh
//! cargo test --release --locked --lib read_bench -- --ignored --nocapture
//! ```
//!
//! `ZAPFAST_BENCH_MESSAGES` changes the chat's length and `ZAPFAST_BENCH_RUNS`
//! how often each read runs. All the data is synthetic: made-up ids and text.

use std::time::Instant;

use super::*;

const CHAT: &str = "12025550100@s.whatsapp.net";

fn setting(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

/// A long chat as people write them: mostly text, a photo in every twenty
/// messages, a link in every fifty and a document in every thousand.
fn content(n: usize) -> Content {
    let media = Media {
        mime: "image/jpeg".into(),
        size: 180_000,
        width: Some(1200),
        height: Some(900),
        album: None,
        path: None,
        hd: false,
        state: Default::default(),
    };
    if n.is_multiple_of(1000) {
        Content::Document {
            media,
            file_name: format!("Notes {n}.pdf"),
            caption: None,
            pages: Some(2),
        }
    } else if n.is_multiple_of(20) {
        Content::Image {
            motion: None,
            caption: None,
            media,
        }
    } else if n.is_multiple_of(50) || n % 50 == 1 {
        Content::text(format!("see https://example.invalid/{n} when you can"))
    } else {
        Content::text(format!(
            "synthetic message {n}: a line of ordinary chat text of ordinary length"
        ))
    }
}

/// What `Archive::media_docs_links` read before it had an index: every row of
/// the chat, once for each list.
fn scan_every_row(archive: &Archive, chat: &str, limit: usize) -> Vec<Message> {
    let read = |columns: &str, filter: &str| -> Vec<Message> {
        archive
            .connection
            .prepare(&format!(
                "SELECT {columns} FROM messages
                 WHERE chat = ?1 AND json_valid(content) AND {filter}
                 ORDER BY timestamp DESC, rowid DESC"
            ))
            .unwrap()
            .query_map(params![chat], searched_message)
            .unwrap()
            .map(Result::unwrap)
            .filter(|row| {
                !matches!(row.content, Content::Text { .. }) || !row.content.web_links().is_empty()
            })
            .take(limit)
            .collect()
    };
    let kind = "json_extract(content, '$.kind')";
    let text = "json_extract(content, '$.text')";
    let mut rows = read(SEARCH_COLUMNS, &format!("{kind} IN ('image', 'video')"));
    rows.extend(read(SEARCH_COLUMNS, &format!("{kind} = 'document'")));
    rows.extend(read(
        BARE_COLUMNS,
        &format!(
            "{kind} = 'text' AND (json_extract(content, '$.preview') IS NOT NULL
             OR {text} LIKE '%http://%' OR {text} LIKE '%https://%' OR {text} LIKE '%www.%')"
        ),
    ));
    rows.sort_by_key(|row| std::cmp::Reverse(row.timestamp));
    rows
}

/// The index follows inserts, edits, deletions and shared timestamps, on an
/// archive that was filled before the index existed.
#[test]
fn the_info_panel_lists_what_reading_every_row_did() {
    let archive = Archive::in_memory().unwrap();
    archive.execute_for_tests("DROP INDEX messages_shared");
    let other = "12025550101@s.whatsapp.net";
    for chat in [CHAT, other] {
        archive.ensure_chat(chat, "Ada").unwrap();
    }
    let insert = |n: usize| {
        let chat = if n.is_multiple_of(7) { other } else { CHAT };
        // Four messages share each second, so ties are ordered too.
        let mut row = super::tests::message(chat, &format!("M{n}"), (n / 4) as i64, false);
        row.content = match n % 9 {
            0 => Content::text("HTTPS://Example.invalid/loud"),
            1 => Content::text("type http:// first"),
            2 => Content::text("www.example.invalid"),
            3 => Content::Video {
                caption: None,
                media: Media {
                    mime: "video/mp4".into(),
                    size: 900_000,
                    width: Some(640),
                    height: Some(480),
                    album: None,
                    path: None,
                    hd: false,
                    state: Default::default(),
                },
                seconds: Some(4),
                gif: false,
                note: false,
            },
            // One of the benchmark's rare documents.
            4 => content(1000),
            _ => content(n),
        };
        row.thumbnail = Some(vec![1, 2, 3]);
        archive.insert_message(&row, None).unwrap();
    };
    (1..=2_000).for_each(insert);
    create_shared_index(&archive.connection).unwrap();
    (2_001..=3_000).for_each(insert);
    let link = serde_json::to_string(&Content::text("now https://example.invalid/e")).unwrap();
    let plain = serde_json::to_string(&Content::text("no longer one")).unwrap();
    for (rule, content) in [("rowid % 31 = 0", link), ("rowid % 37 = 0", plain)] {
        archive
            .connection
            .execute(
                &format!("UPDATE messages SET content = ?1 WHERE {rule}"),
                params![content],
            )
            .unwrap();
    }
    archive.execute_for_tests("DELETE FROM messages WHERE rowid % 41 = 0");

    for chat in [CHAT, other] {
        for limit in [1, 10, 10_000] {
            let expected = scan_every_row(&archive, chat, limit);
            assert!(expected.len() >= limit.min(100), "the sample is not empty");
            assert_eq!(
                format!("{:?}", archive.media_docs_links(chat, limit).unwrap()),
                format!("{expected:?}"),
                "{chat} at {limit}"
            );
        }
    }
}

fn time(label: &str, runs: usize, mut read: impl FnMut() -> usize) {
    let mut rows = 0;
    let mut taken: Vec<f64> = (0..runs)
        .map(|_| {
            let start = Instant::now();
            rows = read();
            start.elapsed().as_secs_f64() * 1000.0
        })
        .collect();
    taken.sort_by(f64::total_cmp);
    println!(
        "READ\t{label}\trows={rows}\tmin_ms={:.2}\tmedian_ms={:.2}\tmax_ms={:.2}",
        taken[0],
        taken[runs / 2],
        taken[runs - 1]
    );
}

/// Files the chat into a new archive at `path`: as it is done now, or as it was
/// before the index, when every insert prepared its statement again.
fn file(path: &Path, messages: usize, now: bool) {
    let _ = std::fs::remove_file(path);
    let archive = Archive::open_encrypted_for_test(path, &[7; 32]).unwrap();
    if !now {
        archive.execute_for_tests("DROP INDEX messages_shared");
        archive.connection.set_prepared_statement_cache_capacity(0);
    }
    archive.ensure_chat(CHAT, "Ada").unwrap();
    let start = Instant::now();
    archive.begin_batch().unwrap();
    for n in 1..=messages {
        let mut row = super::tests::message(CHAT, &format!("M{n}"), n as i64, n % 3 == 0);
        row.content = content(n);
        if matches!(row.content, Content::Image { .. }) {
            row.thumbnail = Some(vec![1; 6_000]);
        }
        archive.insert_message(&row, Some(&[5; 200])).unwrap();
    }
    archive.end_batch().unwrap();
    let seconds = start.elapsed().as_secs_f64();
    drop(archive);
    let bytes = std::fs::metadata(path).unwrap().len();
    println!("WRITE\tnow={now}\tmessages={messages}\tseconds={seconds:.2}\tbytes={bytes}");
}

#[test]
#[ignore = "a benchmark: run alone with --ignored --nocapture"]
fn read_bench() {
    let messages = setting("ZAPFAST_BENCH_MESSAGES", 50_000);
    let runs = setting("ZAPFAST_BENCH_RUNS", 15).max(1);
    let directory = tempfile::tempdir().unwrap();
    // Each order twice, so neither side always runs first.
    for now in [false, true, true, false, false, true, true, false] {
        file(&directory.path().join("cost.db"), messages, now);
    }
    let path = directory.path().join("archive.db");
    file(&path, messages, false);
    let start = Instant::now();
    let archive = Archive::open_encrypted_for_test(&path, &[7; 32]).unwrap();
    println!(
        "UPGRADE\tfirst_open_ms={:.1}",
        start.elapsed().as_secs_f64() * 1000.0
    );
    let limit = crate::model::MEDIA_LIST_LIMIT + 1;
    time("media_docs_links by scan", runs, || {
        scan_every_row(&archive, CHAT, limit).len()
    });
    time("media_docs_links", runs, || {
        archive.media_docs_links(CHAT, limit).unwrap().len()
    });
    // The gallery's pages, from the newest photo and from the oldest, where
    // nothing is left to find.
    let newest = format!("M{}", messages / 20 * 20);
    time("gallery_before (newest)", runs, || {
        archive.gallery_before(CHAT, &newest, 60).unwrap().len()
    });
    time("gallery_after (at the end)", runs, || {
        archive.gallery_after(CHAT, &newest, 60).unwrap().len()
    });
    time("gallery_before (last page)", runs, || {
        archive.gallery_before(CHAT, "M20", 60).unwrap().len()
    });
    time("search_chat_messages (no match)", runs, || {
        archive
            .search_chat_messages(CHAT, "nowhere", None, None, 81)
            .unwrap()
            .len()
    });
    time("messages (newest page)", runs, || {
        archive.messages(CHAT, None, 60).unwrap().len()
    });
    time("chats", runs, || archive.chats().unwrap().len());
}
