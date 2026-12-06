//! Phase 4 Native Chinese & Bilingual Code-Switching NLP Engine (`zh_nlp.rs`).
//!
//! Provides zero-reload `OnceLock<Jieba>` hybrid tokenization (CJK word+char bigrams in parallel
//! with camelCase/snake_case code identifiers), Chinese spoken/written/financial numeral & unit
//! normalization (`NumericQuantity`), double-negation & conditional/exclusion polarity automaton,
//! bilingual alias canonicalization, and local lexical sparse weights for hybrid Dense+Sparse
//! retrieval fallback.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use jieba_rs::Jieba;
use regex::Regex;
use serde::{Deserialize, Serialize};

/// Process-wide global singleton `Jieba` dictionary (loaded strictly ONCE, zero hot-path reload).
static JIEBA: OnceLock<Jieba> = OnceLock::new();

/// Access the global singleton `Jieba` segmenter (pre-loaded once with bilingual tech/finance terms).
#[inline]
pub fn jieba_singleton() -> &'static Jieba {
    JIEBA.get_or_init(|| {
        let mut jb = Jieba::new();
        for term in [
            "读写锁",
            "互斥锁",
            "自旋锁",
            "协程",
            "线程池",
            "数据库连接",
            "连接池",
            "内存泄漏",
            "死锁",
            "限流",
            "熔断",
            "降级",
            "缓存击穿",
            "缓存雪崩",
            "缓存穿透",
            "向量检索",
            "重排序",
            "分库分表",
            "负载均衡",
            "反向代理",
            "提前还款",
            "手续费",
            "分期付款",
            "花呗",
            "借呗",
            "微粒贷",
            "信用卡",
            "验证码",
            "余额宝",
            "网商贷",
        ] {
            jb.add_word(term, Some(100_000), Some("n"));
        }
        jb
    })
}

/// True when `ch` is a CJK Unified Ideograph.
#[inline]
pub fn is_cjk(ch: char) -> bool {
    matches!(
        ch as u32,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0xF900..=0xFAFF
    )
}

/// True if the text contains any CJK characters.
#[inline]
pub fn contains_cjk(text: &str) -> bool {
    text.chars().any(is_cjk)
}

/// Physical / semantic unit class attached to a normalized numeric quantity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnitKind {
    Plain,
    Ratio,
    Multiplier,
    DurationMinutes,
    CurrencyCny,
    CurrencyUsd,
    CurrencyEur,
    CurrencyHkd,
    DataBytes,
}

impl UnitKind {
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Plain => "plain",
            Self::Ratio => "ratio",
            Self::Multiplier => "mult",
            Self::DurationMinutes => "min",
            Self::CurrencyCny => "cny",
            Self::CurrencyUsd => "usd",
            Self::CurrencyEur => "eur",
            Self::CurrencyHkd => "hkd",
            Self::DataBytes => "bytes",
        }
    }
}

/// Normalized numeric value + unit kind extracted from English or Chinese text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NumericQuantity {
    pub value: f64,
    pub unit: UnitKind,
}

impl NumericQuantity {
    /// Produce a deterministic canonical string for exact multiset comparison
    /// (e.g., `1.5万` & `一万五千` & `15000` -> `"15000@plain"`).
    pub fn canonical_key(&self) -> String {
        // Round to 4 decimal places so `0.30000000000000004` == `0.3`.
        let rounded = (self.value * 10_000.0).round() / 10_000.0;
        let num_str = if (rounded - rounded.round()).abs() < 1e-6 {
            format!("{}", rounded.round() as i64)
        } else {
            let s = format!("{rounded:.4}");
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        };
        format!("{num_str}@{}", self.unit.tag())
    }
}

/// Hybrid bilingual tokenization output preserving CJK words, CJK char bigrams, and code identifiers.
#[derive(Debug, Clone, Default)]
pub struct BilingualTokens {
    /// Raw tokens in original sequence order (English words, code identifiers, Jieba CJK words).
    pub raw_tokens: Vec<String>,
    /// Canonical lowercase word-level tokens (with bilingual alias normalization & camel/snake subtokens).
    pub word_tokens: Vec<String>,
    /// Character-level bigrams extracted strictly across CJK segments for fine-grained order sensitivity.
    pub char_bigrams: Vec<String>,
    /// Preserved code / technical identifiers (`RwLock`, `Arc<Mutex<T>>`, `ERR_CONNECTION_REFUSED`, etc.).
    pub code_identifiers: Vec<String>,
    /// Phase 4: Ordered Chinese named entities (Jieba POS `nr/ns/nt/nz`, `《...》` titles, `·` foreign names).
    pub zh_entities: Vec<String>,
}

/// Canonicalize common bilingual technical & financial aliases so code-switched paraphrases
/// (e.g. `读写锁` <-> `rwlock`, `协程` <-> `coroutine`, `美国` <-> `usa`, `开通` <-> `开启`)
/// align cleanly without false entity drift.
pub fn canonicalize_bilingual_alias(tok: &str) -> String {
    let lower = tok.trim().to_ascii_lowercase();
    match lower.as_str() {
        // Technical / CS bilingual aliases
        "读写锁" | "rwlock" | "rw_lock" => "rwlock".to_string(),
        "互斥锁" | "mutex" => "mutex".to_string(),
        "协程" | "coroutine" | "coroutines" => "coroutine".to_string(),
        "线程池" | "threadpool" | "thread_pool" => "threadpool".to_string(),
        "死锁" | "deadlock" => "deadlock".to_string(),
        "内存泄漏" | "内存泄露" | "memory_leak" | "memleak" => "memory_leak".to_string(),
        "异步" | "async" | "asynchronous" => "async".to_string(),
        "并发" | "concurrency" | "concurrent" => "concurrency".to_string(),
        "连接超时" | "connection_timeout" | "timeout" => "connection_timeout".to_string(),
        "连接拒绝" | "err_connection_refused" | "connection_refused" => {
            "err_connection_refused".to_string()
        }
        "数据库" | "db" | "database" => "database".to_string(),
        "缓存" | "cache" | "kvcache" => "cache".to_string(),
        "大模型" | "llm" | "大语言模型" => "llm".to_string(),
        "人工智能" | "ai" | "artificial_intelligence" => "artificial_intelligence".to_string(),
        "机器学习" | "ml" | "machine_learning" => "machine_learning".to_string(),
        "向量" | "embedding" | "embeddings" | "vector" => "embedding".to_string(),
        "微调" | "finetune" | "fine-tune" | "fine_tune" => "finetune".to_string(),
        "容器" | "docker" => "docker".to_string(),
        "k8s" | "kubernetes" => "kubernetes".to_string(),
        "js" | "javascript" => "javascript".to_string(),
        "ts" | "typescript" => "typescript".to_string(),
        // Geo / General aliases
        "美国" | "usa" | "us" | "u.s." | "u.s.a." | "america" | "united_states" => {
            "united_states".to_string()
        }
        "英国" | "uk" | "u.k." | "britain" | "united_kingdom" => "united_kingdom".to_string(),
        "中国" | "china" | "prc" => "china".to_string(),
        "纽约" | "nyc" | "new_york" => "new_york".to_string(),
        "北京" | "beijing" => "beijing".to_string(),
        "上海" | "shanghai" => "shanghai".to_string(),
        // Chinese domain/action synonyms (banking / fintech / general QA)
        "开启" | "开通" | "启用" => "open_enable".to_string(),
        "关闭" | "取消" | "停用" | "关掉" => "close_disable".to_string(),
        "怎样" | "怎么" | "如何" | "咋" | "咋样" => "how_zh".to_string(),
        "费用" | "收费" | "手续费" | "费率" => "fee_cost".to_string(),
        "还钱" | "还款" => "repay".to_string(),
        "借钱" | "借款" | "贷款" => "borrow_loan".to_string(),
        "限额" | "额度" => "credit_limit".to_string(),
        "微粒贷" => "weilidai".to_string(),
        "花呗" | "蚂蚁花呗" => "huabei".to_string(),
        "借呗" | "蚂蚁借呗" => "jiebei".to_string(),
        other => other.trim_end_matches("'s").to_string(),
    }
}

/// Split camelCase or snake_case identifier into lowercased constituent subtokens.
fn split_code_subtokens(ident: &str) -> Vec<String> {
    let mut parts = Vec::new();
    for piece in ident.split(['_', '-', ':', '<', '>', '(', ')', '.', '/']) {
        if piece.is_empty() {
            continue;
        }
        let mut cur = String::new();
        let chars: Vec<char> = piece.chars().collect();
        for i in 0..chars.len() {
            let c = chars[i];
            let prev_lower = i > 0 && chars[i - 1].is_ascii_lowercase();
            let next_lower = i + 1 < chars.len() && chars[i + 1].is_ascii_lowercase();
            if i > 0 && c.is_ascii_uppercase() && (prev_lower || next_lower) && !cur.is_empty() {
                parts.push(cur.to_ascii_lowercase());
                cur.clear();
            }
            cur.push(c);
        }
        if !cur.is_empty() {
            parts.push(cur.to_ascii_lowercase());
        }
    }
    parts
}

/// True if an ASCII token looks like a technical/code identifier (camelCase, snake_case,
/// ALL_CAPS_ERROR, generic type `Arc<Mutex<T>>`, or versioned identifier `bge-m3`).
pub fn is_code_identifier(tok: &str) -> bool {
    if tok.len() < 2 || !tok.is_ascii() {
        return false;
    }
    let has_upper = tok.chars().any(|c| c.is_ascii_uppercase());
    let has_lower = tok.chars().any(|c| c.is_ascii_lowercase());
    let has_underscore = tok.contains('_');
    let has_generic = tok.contains('<') && tok.contains('>');
    let has_scope = tok.contains("::");
    let has_dash_digit = tok.contains('-') && tok.chars().any(|c| c.is_ascii_digit());
    let all_caps_snake = has_underscore
        && tok
            .chars()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_');
    let camel_case = has_upper && has_lower && tok.chars().skip(1).any(|c| c.is_ascii_uppercase());
    camel_case || all_caps_snake || has_generic || has_scope || has_dash_digit || has_underscore
}

fn code_or_latin_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        // Matches generic code types like `Arc<Mutex<T>>`, scoped names `std::sync::RwLock`,
        // error constants `ERR_CONNECTION_REFUSED`, hyphenated terms `bge-m3`, and normal words.
        Regex::new(
            r"[A-Za-z][A-Za-z0-9_]*(?:::[A-Za-z0-9_]+)*(?:<[A-Za-z0-9_:<>,\s]+>)?|[A-Za-z0-9][A-Za-z0-9'._-]*",
        )
        .expect("valid code/latin regex")
    })
}

fn zh_compound_entity_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"《([^《》]{2,24})》|“([^“”]{2,18})”|([\u4e00-\u9fff]{1,6}[·•][\u4e00-\u9fff]{1,6}(?:[·•][\u4e00-\u9fff]{1,6})?)",
        )
        .expect("valid zh compound entity regex")
    })
}

/// Run hybrid bilingual tokenization:
/// - CJK runs -> `jieba_singleton().tag(run, true)` (word-level + HMM POS proper nouns) + character bigrams.
/// - Latin/Code runs -> preserves raw code identifiers (`RwLock`, `Arc<Mutex<T>>`, `ERR_CONNECTION_REFUSED`)
///   plus normalized lowercase / alias-canonicalized tokens.
pub fn tokenize_bilingual(text: &str) -> BilingualTokens {
    let mut out = BilingualTokens::default();
    let mut entity_spans: Vec<(usize, String)> = Vec::new();
    for caps in zh_compound_entity_regex().captures_iter(text) {
        if let Some(m) = caps.get(1).or_else(|| caps.get(2)).or_else(|| caps.get(3)) {
            let ent = canonicalize_bilingual_alias(m.as_str().trim());
            if ent.chars().count() >= 2 {
                entity_spans.push((m.start(), ent));
            }
        }
    }
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    let mut byte_pos = 0;

    while i < chars.len() {
        if is_cjk(chars[i]) {
            let start = i;
            let run_byte_start = byte_pos;
            while i < chars.len() && is_cjk(chars[i]) {
                byte_pos += chars[i].len_utf8();
                i += 1;
            }
            let run: String = chars[start..i].iter().collect();
            // Character bigrams across the contiguous CJK run.
            let run_chars = &chars[start..i];
            for w in run_chars.windows(2) {
                let mut bg = String::with_capacity(8);
                bg.push(w[0]);
                bg.push(w[1]);
                out.char_bigrams.push(bg);
            }
            // Jieba word-level segmentation + HMM POS proper-noun extraction using process-global singleton.
            let mut local_offset = 0;
            for tagged in jieba_singleton().tag(&run, true) {
                let trimmed = tagged.word.trim();
                let tok_byte = run_byte_start + local_offset;
                local_offset += tagged.word.len();
                if trimmed.is_empty() {
                    continue;
                }
                out.raw_tokens.push(trimmed.to_string());
                let canon = canonicalize_bilingual_alias(trimmed);
                out.word_tokens.push(canon.clone());
                let is_proper = matches!(
                    tagged.tag,
                    "nr" | "ns" | "nt" | "nz" | "nrfg" | "nrt" | "nw"
                );
                if is_proper && trimmed.chars().count() >= 2 && !is_zh_stopword(trimmed) {
                    entity_spans.push((tok_byte, canon));
                }
            }
        } else {
            let start = i;
            while i < chars.len() && !is_cjk(chars[i]) {
                byte_pos += chars[i].len_utf8();
                i += 1;
            }
            let run: String = chars[start..i].iter().collect();
            for m in code_or_latin_regex().find_iter(&run) {
                let raw = m.as_str().trim_matches('.');
                if raw.is_empty() {
                    continue;
                }
                out.raw_tokens.push(raw.to_string());
                let lower = raw.to_ascii_lowercase();
                if is_code_identifier(raw) {
                    let norm_ident = lower.replace(' ', "");
                    if !out.code_identifiers.contains(&norm_ident) {
                        out.code_identifiers.push(norm_ident.clone());
                    }
                    let alias = canonicalize_bilingual_alias(&norm_ident);
                    out.word_tokens.push(alias);
                    // Also index constituent subtokens for cross-form recall (`Arc<Mutex<T>>` -> `arc`, `mutex`).
                    for sub in split_code_subtokens(raw) {
                        if sub.len() >= 2 && sub != norm_ident {
                            let sub_alias = canonicalize_bilingual_alias(&sub);
                            if !out.code_identifiers.contains(&sub_alias)
                                && matches!(sub_alias.as_str(), "rwlock" | "mutex" | "arc")
                            {
                                out.code_identifiers.push(sub_alias.clone());
                            }
                            out.word_tokens.push(sub_alias);
                        }
                    }
                } else {
                    let alias = canonicalize_bilingual_alias(&lower);
                    out.word_tokens.push(alias);
                }
            }
        }
    }

    entity_spans.sort_by_key(|(pos, _)| *pos);
    for (_, ent) in entity_spans {
        if !out.zh_entities.contains(&ent) {
            out.zh_entities.push(ent);
        }
    }

    out
}

/// Chinese stopwords & filler particles excluded from salient content tokens.
pub fn is_zh_stopword(w: &str) -> bool {
    matches!(
        w,
        "的" | "了"
            | "吗"
            | "呢"
            | "啊"
            | "吧"
            | "呀"
            | "哦"
            | "哈"
            | "么"
            | "是"
            | "在"
            | "有"
            | "和"
            | "与"
            | "及"
            | "或"
            | "就"
            | "都"
            | "也"
            | "还"
            | "很"
            | "非常"
            | "比较"
            | "太"
            | "最"
            | "更"
            | "个"
            | "这"
            | "那"
            | "这个"
            | "那个"
            | "这些"
            | "那些"
            | "什么"
            | "哪个"
            | "哪里"
            | "怎么"
            | "怎样"
            | "如何"
            | "how_zh"
            | "为什么"
            | "请问"
            | "帮我"
            | "麻烦"
            | "请"
            | "一下"
            | "可以"
            | "能"
            | "会"
            | "要"
            | "想"
            | "我"
            | "你"
            | "他"
            | "她"
            | "它"
            | "我们"
            | "你们"
            | "他们"
            | "自己"
            | "如果"
            | "要是"
            | "但是"
            | "可是"
            | "因为"
            | "所以"
            | "然后"
            | "以及"
            | "还是"
            | "或者"
            | "是否"
            | "能不能"
            | "会不会"
            | "是不是"
            | "有没有"
            | "可不可以"
    )
}

/// True if token is a Chinese directional preposition or role marker (`从/到/把/给/比/向/由/往/对`).
pub fn is_zh_directional_prep(w: &str) -> bool {
    matches!(
        w,
        "从" | "到"
            | "往"
            | "向"
            | "把"
            | "被"
            | "给"
            | "比"
            | "由"
            | "至"
            | "对"
            | "飞往"
            | "转给"
            | "借给"
    )
}

// ============================================================================
// Upgrade 1.2: Chinese Spoken/Written/Financial Numeral & Unit Normalizer
// ============================================================================

/// Parse a pure Chinese numeral string (e.g. `一万五千`, `壹万伍仟`, `两千三百零五`, `十五`, `三点五`)
/// into its numeric `f64` value.
pub fn parse_chinese_numeral(raw: &str) -> Option<f64> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    if s == "半" {
        return Some(0.5);
    }

    // Handle decimal `点` (e.g. `三点五`, `一点五万`).
    if let Some((int_part, frac_part)) = s.split_once('点') {
        // Check if frac_part ends with a large unit (`万`/`亿`/`千`/`百`).
        let (frac_digits, unit_mult) = if let Some(stripped) = frac_part.strip_suffix('亿') {
            (stripped, 1e8)
        } else if let Some(stripped) = frac_part.strip_suffix('万') {
            (stripped, 1e4)
        } else if let Some(stripped) = frac_part
            .strip_suffix('千')
            .or_else(|| frac_part.strip_suffix('仟'))
        {
            (stripped, 1e3)
        } else if let Some(stripped) = frac_part
            .strip_suffix('百')
            .or_else(|| frac_part.strip_suffix('佰'))
        {
            (stripped, 1e2)
        } else {
            (frac_part, 1.0)
        };
        let int_val = if int_part.is_empty() {
            0.0
        } else {
            parse_chinese_integer(int_part)?
        };
        let mut frac_val = 0.0_f64;
        let mut place = 0.1_f64;
        for ch in frac_digits.chars() {
            let d = zh_digit(ch)? as f64;
            frac_val += d * place;
            place *= 0.1;
        }
        return Some((int_val + frac_val) * unit_mult);
    }

    parse_chinese_integer(s)
}

fn zh_digit(ch: char) -> Option<u64> {
    match ch {
        '零' | '〇' | '0' => Some(0),
        '一' | '壹' | '1' => Some(1),
        '二' | '两' | '俩' | '贰' | '貳' | '2' => Some(2),
        '三' | '叁' | '參' | '3' => Some(3),
        '四' | '肆' | '4' => Some(4),
        '五' | '伍' | '5' => Some(5),
        '六' | '陆' | '陸' | '6' => Some(6),
        '七' | '柒' | '7' => Some(7),
        '八' | '捌' | '8' => Some(8),
        '九' | '玖' | '9' => Some(9),
        _ => None,
    }
}

fn parse_chinese_integer(s: &str) -> Option<f64> {
    let chars: Vec<char> = s.chars().collect();
    if chars.is_empty() {
        return None;
    }
    // Single-char colloquial shorthand handled cleanly, pure digit string like `二零二四` -> 2024.
    if chars.len() >= 2 && chars.iter().all(|&c| zh_digit(c).is_some()) {
        let mut val = 0.0_f64;
        for c in chars {
            val = val * 10.0 + zh_digit(c)? as f64;
        }
        return Some(val);
    }

    let mut total = 0.0_f64;
    let mut section = 0.0_f64;
    let mut number = 0.0_f64;
    let mut has_number = false;
    let mut last_unit: f64 = 1.0;
    let mut saw_zero = false;
    let mut matched_any = false;

    for ch in chars {
        if let Some(d) = zh_digit(ch) {
            matched_any = true;
            if d == 0 {
                saw_zero = true;
                number = 0.0;
                has_number = false;
            } else {
                number = d as f64;
                has_number = true;
            }
        } else {
            let unit = match ch {
                '十' | '拾' => 10.0,
                '百' | '佰' => 100.0,
                '千' | '仟' => 1000.0,
                '万' | '萬' => 10_000.0,
                '亿' | '億' => 100_000_000.0,
                _ => return None,
            };
            matched_any = true;
            if unit >= 10_000.0 {
                let sec_val = section + if has_number { number } else { 0.0 };
                let eff = if sec_val == 0.0 { 1.0 } else { sec_val };
                total += eff * unit;
                section = 0.0;
                number = 0.0;
                has_number = false;
                last_unit = unit;
                saw_zero = false;
            } else {
                let digit = if has_number { number } else { 1.0 };
                section += digit * unit;
                number = 0.0;
                has_number = false;
                last_unit = unit;
                saw_zero = false;
            }
        }
    }

    if !matched_any {
        return None;
    }

    // Colloquial trailing implied unit: e.g. `一万五` -> 15000, `两千三` -> 2300, `三百五` -> 350.
    let trailing = if has_number {
        if !saw_zero && last_unit >= 100.0 && (section == 0.0 || last_unit < 10_000.0) {
            number * (last_unit / 10.0)
        } else {
            number
        }
    } else {
        0.0
    };

    Some(total + section + trailing)
}

/// Mask out common Chinese non-numeric idioms so `"一下"`, `"一定"`, `"一样"`, `"一起"`, `"万一"`,
/// `"千万"`, `"十分"`, `"唯一"`, `"统一"` do not produce false numeric vetoes.
fn strip_non_numeric_zh_idioms(text: &str) -> String {
    const IDIOMS: [&str; 27] = [
        "一下",
        "一起",
        "一定",
        "一样",
        "一般",
        "一直",
        "一点",
        "一些",
        "一切",
        "一共",
        "一致",
        "一方面",
        "另一方面",
        "万一",
        "千万",
        "十分",
        "唯一",
        "统一",
        "同一",
        "不一",
        "万分感谢",
        "万分抱歉",
        "一贯",
        "一向",
        "一再",
        "一目了然",
        "一举两得",
    ];
    let mut cleaned = text.to_string();
    for idiom in IDIOMS {
        if cleaned.contains(idiom) {
            cleaned = cleaned.replace(idiom, " ");
        }
    }
    cleaned
}

fn zh_numeric_master_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        // Ordered from most-specific compound patterns (percent/ratio/duration/currency/multiplier)
        // down to general Arabic+scale, Chinese numerals, and English word numbers.
        Regex::new(concat!(
            // 1. Chinese `百分之X` (e.g. `百分之三十`, `百分之30`, `百分之五点五`)
            r"(?P<zh_pct>百分之(?:\d+(?:\.\d+)?|[零〇一二两俩三四五六七八九十百千万亿壹贰叁肆伍陆柒捌玖拾佰仟点]+))",
            // 2. Chinese ratio `X成` / `一半` (e.g. `三成`, `七成半`, `一半`)
            r"|(?P<half>一半)",
            r"|(?P<cheng>[一二两三四五六七八九十\d](?:\.\d)?成半?)",
            // 3. Duration `半小时` / `X小时` / `X分钟` (avoid bare `分` which collides with `分12期`/`90分`)
            r"|(?P<dur>(?:\d+(?:[.,]\d+)?|半|[零〇一二两三四五六七八九十百千万壹贰叁肆伍陆柒捌玖拾佰仟点]+)(?:个)?(?:小时整|小时|钟头|分钟|hours?|hrs?|mins?|minutes?))",
            // 4. Multiplier `X倍`
            r"|(?P<mult>(?:\d+(?:[.,]\d+)?|[零〇一二两三四五六七八九十百千万壹贰叁肆伍陆柒捌玖拾佰仟点]+)倍)",
            // 5. Arabic number with optional Chinese scale (`万/千/百/亿`) & optional `%` or currency (`元/块/美元/USD/CNY/RMB`)
            r"|(?P<arabic>\d+(?:,\d{3})*(?:\.\d+)?(?:\s*(?:万|萬|千|仟|百|佰|亿|億))?(?:%|元|块钱|块|人民币|美元|美金|港币|欧元|GB|MB|KB|TB|gb|mb|kb|tb)?)",
            // 6. Chinese numeral with optional currency (`三千元`, `九十六美元`, `一万五千`, `两千三百`)
            r"|(?P<zh_num>[零〇一二两俩三四五六七八九十百千万亿壹贰叁肆伍陆柒捌玖拾佰仟萬億点]{1,12}(?:美元|美金|欧元|港币|人民币|块钱|元|块)?)",
            // 7. English word numbers (excluding pronoun `one`)
            r"|(?i:\b(?P<en_word>zero|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion|first|second|third|fourth|fifth)\b)"
        ))
        .expect("valid bilingual numeric regex")
    })
}

fn parse_arabic_with_scale(raw: &str) -> Option<(f64, UnitKind)> {
    let mut s = raw.trim().replace(',', "");
    let mut unit = UnitKind::Plain;

    if let Some(st) = s.strip_suffix('%') {
        let base = st.trim().parse::<f64>().ok()?;
        return Some((base / 100.0, UnitKind::Ratio));
    }
    // CRITICAL: Check multi-character foreign currencies (`美元`/`欧元`/`港币`) BEFORE single-char `元`/`块`!
    if let Some(st) = s.strip_suffix("美元").or_else(|| s.strip_suffix("美金")) {
        s = st.trim().to_string();
        unit = UnitKind::CurrencyUsd;
    } else if let Some(st) = s.strip_suffix("欧元") {
        s = st.trim().to_string();
        unit = UnitKind::CurrencyEur;
    } else if let Some(st) = s.strip_suffix("港币") {
        s = st.trim().to_string();
        unit = UnitKind::CurrencyHkd;
    } else if let Some(st) = s
        .strip_suffix("块钱")
        .or_else(|| s.strip_suffix("人民币"))
        .or_else(|| s.strip_suffix('元'))
        .or_else(|| s.strip_suffix('块'))
    {
        s = st.trim().to_string();
        unit = UnitKind::CurrencyCny;
    } else if let Some(st) = s.strip_suffix("TB").or_else(|| s.strip_suffix("tb")) {
        let base = st.trim().parse::<f64>().ok()?;
        return Some((
            base * 1024.0 * 1024.0 * 1024.0 * 1024.0,
            UnitKind::DataBytes,
        ));
    } else if let Some(st) = s.strip_suffix("GB").or_else(|| s.strip_suffix("gb")) {
        let base = st.trim().parse::<f64>().ok()?;
        return Some((base * 1024.0 * 1024.0 * 1024.0, UnitKind::DataBytes));
    } else if let Some(st) = s.strip_suffix("MB").or_else(|| s.strip_suffix("mb")) {
        let base = st.trim().parse::<f64>().ok()?;
        return Some((base * 1024.0 * 1024.0, UnitKind::DataBytes));
    } else if let Some(st) = s.strip_suffix("KB").or_else(|| s.strip_suffix("kb")) {
        let base = st.trim().parse::<f64>().ok()?;
        return Some((base * 1024.0, UnitKind::DataBytes));
    }

    let (num_part, scale) = if let Some(st) = s.strip_suffix('亿').or_else(|| s.strip_suffix('億'))
    {
        (st.trim(), 1e8)
    } else if let Some(st) = s.strip_suffix('万').or_else(|| s.strip_suffix('萬')) {
        (st.trim(), 1e4)
    } else if let Some(st) = s.strip_suffix('千').or_else(|| s.strip_suffix('仟')) {
        (st.trim(), 1e3)
    } else if let Some(st) = s.strip_suffix('百').or_else(|| s.strip_suffix('佰')) {
        (st.trim(), 1e2)
    } else {
        (s.as_str(), 1.0)
    };

    let base = num_part.parse::<f64>().ok()?;
    Some((base * scale, unit))
}

fn parse_en_word_num(raw: &str) -> Option<f64> {
    match raw.to_ascii_lowercase().as_str() {
        "zero" => Some(0.0),
        "one" | "first" => Some(1.0),
        "two" | "second" => Some(2.0),
        "three" | "third" => Some(3.0),
        "four" | "fourth" => Some(4.0),
        "five" | "fifth" => Some(5.0),
        "six" => Some(6.0),
        "seven" => Some(7.0),
        "eight" => Some(8.0),
        "nine" => Some(9.0),
        "ten" => Some(10.0),
        "eleven" => Some(11.0),
        "twelve" => Some(12.0),
        "thirteen" => Some(13.0),
        "fourteen" => Some(14.0),
        "fifteen" => Some(15.0),
        "sixteen" => Some(16.0),
        "seventeen" => Some(17.0),
        "eighteen" => Some(18.0),
        "nineteen" => Some(19.0),
        "twenty" => Some(20.0),
        "thirty" => Some(30.0),
        "forty" => Some(40.0),
        "fifty" => Some(50.0),
        "sixty" => Some(60.0),
        "seventy" => Some(70.0),
        "eighty" => Some(80.0),
        "ninety" => Some(90.0),
        "hundred" => Some(100.0),
        "thousand" => Some(1000.0),
        "million" => Some(1_000_000.0),
        "billion" => Some(1_000_000_000.0),
        _ => None,
    }
}

/// Extract all normalized `(f64, UnitKind)` numeric quantities from English, Chinese, or code-switched text.
pub fn extract_normalized_quantities(text: &str) -> Vec<NumericQuantity> {
    let cleaned = strip_non_numeric_zh_idioms(text);
    let mut out = Vec::new();

    for caps in zh_numeric_master_regex().captures_iter(&cleaned) {
        if let Some(m) = caps.name("zh_pct") {
            let body = m.as_str().trim_start_matches("百分之");
            let val = body
                .parse::<f64>()
                .ok()
                .or_else(|| parse_chinese_numeral(body));
            if let Some(v) = val {
                out.push(NumericQuantity {
                    value: v / 100.0,
                    unit: UnitKind::Ratio,
                });
            }
        } else if caps.name("half").is_some() {
            out.push(NumericQuantity {
                value: 0.5,
                unit: UnitKind::Ratio,
            });
        } else if let Some(m) = caps.name("cheng") {
            let s = m.as_str();
            let has_half = s.ends_with("成半");
            let body = s.trim_end_matches("成半").trim_end_matches('成');
            let base = body
                .parse::<f64>()
                .ok()
                .or_else(|| parse_chinese_numeral(body));
            if let Some(v) = base {
                let extra = if has_half { 0.5 } else { 0.0 };
                out.push(NumericQuantity {
                    value: (v + extra) / 10.0,
                    unit: UnitKind::Ratio,
                });
            }
        } else if let Some(m) = caps.name("dur") {
            let s = m.as_str();
            let lower = s.to_ascii_lowercase();
            let is_hour = s.contains("小时")
                || s.contains("钟头")
                || lower.ends_with("hour")
                || lower.ends_with("hours")
                || lower.ends_with("hr")
                || lower.ends_with("hrs");
            let body = s
                .trim_end_matches("小时整")
                .trim_end_matches("小时")
                .trim_end_matches("钟头")
                .trim_end_matches("分钟")
                .trim_end_matches('分')
                .trim_end_matches("hours")
                .trim_end_matches("hour")
                .trim_end_matches("hrs")
                .trim_end_matches("hr")
                .trim_end_matches("minutes")
                .trim_end_matches("minute")
                .trim_end_matches("mins")
                .trim_end_matches("min")
                .trim_end_matches('个')
                .trim();
            let base = body
                .replace(',', "")
                .parse::<f64>()
                .ok()
                .or_else(|| parse_chinese_numeral(body));
            if let Some(v) = base {
                let mins = if is_hour { v * 60.0 } else { v };
                out.push(NumericQuantity {
                    value: mins,
                    unit: UnitKind::DurationMinutes,
                });
            }
        } else if let Some(m) = caps.name("mult") {
            let body = m.as_str().trim_end_matches('倍').trim();
            let base = body
                .replace(',', "")
                .parse::<f64>()
                .ok()
                .or_else(|| parse_chinese_numeral(body));
            if let Some(v) = base {
                out.push(NumericQuantity {
                    value: v,
                    unit: UnitKind::Multiplier,
                });
            }
        } else if let Some(m) = caps.name("arabic") {
            if let Some((v, unit)) = parse_arabic_with_scale(m.as_str()) {
                out.push(NumericQuantity { value: v, unit });
            }
        } else if let Some(m) = caps.name("zh_num") {
            let raw = m.as_str();
            // Skip lone `点` or lone pronoun-like single `一` (e.g. `一个`, `一次` without explicit magnitude)
            // while keeping explicit single digits `二..九`, `十`, `百`, `千`, `万`, or any currency/multi-char numeral!
            let (body, unit) = if let Some(st) = raw
                .strip_suffix("美元")
                .or_else(|| raw.strip_suffix("美金"))
            {
                (st, UnitKind::CurrencyUsd)
            } else if let Some(st) = raw.strip_suffix("欧元") {
                (st, UnitKind::CurrencyEur)
            } else if let Some(st) = raw.strip_suffix("港币") {
                (st, UnitKind::CurrencyHkd)
            } else if let Some(st) = raw
                .strip_suffix("块钱")
                .or_else(|| raw.strip_suffix("人民币"))
                .or_else(|| raw.strip_suffix('元'))
                .or_else(|| raw.strip_suffix('块'))
            {
                (st, UnitKind::CurrencyCny)
            } else {
                (raw, UnitKind::Plain)
            };
            if body.is_empty() || body == "点" || (body == "一" && unit == UnitKind::Plain) {
                continue;
            }
            if let Some(v) = parse_chinese_numeral(body) {
                out.push(NumericQuantity { value: v, unit });
            }
        } else if let Some(m) = caps.name("en_word") {
            if let Some(v) = parse_en_word_num(m.as_str()) {
                out.push(NumericQuantity {
                    value: v,
                    unit: UnitKind::Plain,
                });
            }
        }
    }

    out
}

// ============================================================================
// Upgrade 1.3: Bilingual Negation, Double-Negation & Exclusion Automaton
// ============================================================================

/// Result of the lightweight bilingual polarity & exclusion constraint state machine.
#[derive(Debug, Clone, Default)]
pub struct PolarityAutomatonResult {
    /// Net negation parity (true = negative polarity after cancelling double negations).
    pub negated: bool,
    /// Number of double-negation patterns cancelled back to affirmative.
    pub double_negations_resolved: usize,
    /// Canonical exclusion / scope clauses extracted (`除了...以外`, `仅限`, `不含`, `除非`, `排除`, etc.).
    pub exclusion_clauses: Vec<String>,
    /// Bitmask of Chinese + English antonym groups observed.
    pub antonym_group_mask: u64,
    /// Polarity direction bits corresponding to `antonym_group_mask` (bit 0 = net negation).
    pub polarity_mask: u64,
}

fn exclusion_clause_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(concat!(
            r"(?P<zh_except>除了[^，。？！,?!]{1,18}?(?:以外|之外))",
            r"|(?P<zh_cond>(?:除非|仅限|仅支持|只支持|仅适用于|不含|不包括|不包含|排除|除此之外)[^，。？！,?!]{0,16})",
            r"|(?i:\b(?P<en_exc>(?:except|excluding|unless|only\s+for)\s+[a-z0-9_ -]{2,24}))"
        ))
        .expect("valid exclusion regex")
    })
}

/// Evaluate bilingual negation parity, double-negation cancellation, A-not-A Chinese question
/// neutrality, conditional/exclusion constraints, and bilingual antonym pairs.
pub fn analyze_bilingual_polarity(text: &str, raw_tokens: &[String]) -> PolarityAutomatonResult {
    let mut res = PolarityAutomatonResult::default();
    let mut working = text.to_string();

    // Step 1: Extract explicit conditional/exclusion clauses BEFORE neutralizing tokens.
    for caps in exclusion_clause_regex().captures_iter(text) {
        let raw_clause = caps
            .name("zh_except")
            .or_else(|| caps.name("zh_cond"))
            .or_else(|| caps.name("en_exc"))
            .map(|m| m.as_str().trim())
            .unwrap_or("");
        if !raw_clause.is_empty() {
            // Normalize clause tokens via bilingual aliases so `除了VIP以外` == `除了vip之外`.
            let norm_toks: Vec<String> = tokenize_bilingual(raw_clause)
                .word_tokens
                .into_iter()
                .filter(|t| !matches!(t.as_str(), "以外" | "之外" | "的" | "了"))
                .collect();
            let canonical = norm_toks.join("_");
            if !canonical.is_empty() && !res.exclusion_clauses.contains(&canonical) {
                res.exclusion_clauses.push(canonical);
            }
        }
    }
    res.exclusion_clauses.sort();

    // Step 2: Double-negation automaton — detect and cancel Chinese/English double negations
    // back to affirmative polarity!
    const DOUBLE_NEGATIONS: [&str; 16] = [
        "并非不能",
        "并不是不能",
        "绝非不能",
        "不得不",
        "没有不",
        "不可不",
        "未尝不可",
        "不会不",
        "不能不",
        "不是不",
        "无不",
        "非得不",
        "不可能不",
        "并非没有",
        "不是没有",
        "not impossible",
    ];
    for dn in DOUBLE_NEGATIONS {
        while working.contains(dn) {
            res.double_negations_resolved += 1;
            working = working.replacen(dn, " ", 1);
        }
    }
    // Also handle `非...不可` split double negation (e.g. `非去不可`, `非还不可`).
    static FEI_BUKE_RE: OnceLock<Regex> = OnceLock::new();
    let fei_re = FEI_BUKE_RE.get_or_init(|| Regex::new(r"非[\p{Han}]{1,4}不可").expect("regex"));
    let fei_count = fei_re.find_iter(&working).count();
    if fei_count > 0 {
        res.double_negations_resolved += fei_count;
        working = fei_re.replace_all(&working, " ").into_owned();
    }

    // Step 3: Neutralize Chinese A-not-A neutral interrogatives (`能不能`, `是不是`, `有没有`,
    // `会不会`, `可不可以`, `好不好`, `对不对`, `要不要`, `行不行`) so `"花呗能不能分期"` and
    // `"花呗可以分期吗"` have IDENTICAL affirmative polarity instead of false PolarityFlip!
    const A_NOT_A: [&str; 14] = [
        "能不能",
        "会不会",
        "是不是",
        "有没有",
        "可不可以",
        "好不好",
        "对不对",
        "要不要",
        "行不行",
        "算不算",
        "用不用",
        "需不需要",
        "影不影响",
        "扣不扣",
    ];
    for ana in A_NOT_A {
        if working.contains(ana) {
            working = working.replace(ana, " ");
        }
    }
    // Neutralize non-negation lexicalized words containing `不`/`没`/`未`/`无`.
    const NEUTRAL_WORDS: [&str; 30] = [
        "不同",
        "不一样",
        "差不多",
        "不错",
        "没关系",
        "没事",
        "无线",
        "无限",
        "未来",
        "未知",
        "未必",
        "不仅",
        "不但",
        "不断",
        "不少",
        "不必",
        "不免",
        "不知",
        "不止",
        "不管",
        "不论",
        "无论",
        "不锈钢",
        "不相上下",
        "不定期",
        "没准",
        "没想到",
        "无穷",
        "无尽",
        "无非",
    ];
    for nw in NEUTRAL_WORDS {
        if working.contains(nw) {
            working = working.replace(nw, " ");
        }
    }

    // Step 4: Count remaining single-negation & prohibition triggers on the neutralized string.
    let mut neg_count = 0_usize;
    let neutralized_tokens = tokenize_bilingual(&working);
    for raw in &neutralized_tokens.raw_tokens {
        let lower = raw.to_ascii_lowercase();
        let is_en_neg = matches!(
            lower.as_str(),
            "not"
                | "never"
                | "no"
                | "none"
                | "without"
                | "neither"
                | "nor"
                | "cannot"
                | "can't"
                | "won't"
                | "don't"
                | "doesn't"
                | "didn't"
                | "isn't"
                | "aren't"
                | "wasn't"
                | "weren't"
                | "hasn't"
                | "haven't"
                | "hadn't"
                | "shouldn't"
                | "wouldn't"
                | "couldn't"
        ) || lower.ends_with("n't");

        let is_zh_neg = matches!(
            raw.as_str(),
            "不" | "没"
                | "没有"
                | "无"
                | "非"
                | "未"
                | "别"
                | "勿"
                | "切忌"
                | "禁止"
                | "取消"
                | "关闭"
                | "暂停"
                | "停止"
                | "拒绝"
                | "不能"
                | "无法"
                | "不可"
                | "不得"
                | "不要"
                | "不行"
                | "不会"
                | "不是"
                | "还没"
                | "还未"
                | "未能"
                | "无权"
                | "无效"
                | "不含"
                | "不包括"
                | "不包含"
        ) || (contains_cjk(raw)
            && (raw.starts_with('不')
                || raw.starts_with('没')
                || raw.starts_with('未')
                || raw.starts_with("禁止")
                || raw.starts_with("无法")
                || raw.starts_with("切忌")
                || raw.starts_with("拒绝")));

        if is_en_neg || is_zh_neg {
            neg_count += 1;
        }
    }

    res.negated = neg_count % 2 == 1;
    if res.negated {
        res.polarity_mask |= 1;
    }

    // Step 5: Bilingual Antonym Polarity Pairs (bits 1..62).
    const BILINGUAL_ANTONYMS: [(&[&str], &[&str]); 38] = [
        (
            &["increase", "增加", "提高", "上升", "涨", "提额"],
            &["decrease", "减少", "降低", "下降", "降", "降额"],
        ),
        (&["more", "更多"], &["less", "更少"]),
        (&["greater", "大于"], &["smaller", "小于"]),
        (&["higher", "更高"], &["lower", "更低"]),
        (
            &["before", "之前", "提前"],
            &["after", "之后", "延期", "推迟"],
        ),
        (
            &["above", "以上", "超过"],
            &["below", "以下", "以内", "不超过"],
        ),
        (&["north", "北", "北方"], &["south", "南", "南方"]),
        (&["east", "东", "东方"], &["west", "西", "西方"]),
        (&["left", "左", "左边"], &["right", "右", "右边"]),
        (&["older"], &["younger"]),
        (&["win", "赢", "胜"], &["lose", "输", "败"]),
        (
            &["buy", "买", "买入", "购买"],
            &["sell", "卖", "卖出", "出售"],
        ),
        (
            &["start", "开始", "启动"],
            &["stop", "停止", "暂停", "终止"],
        ),
        (&["true", "真"], &["false", "假"]),
        (
            &["allow", "允许", "支持"],
            &["deny", "禁止", "拒绝", "不支持"],
        ),
        (
            &["include", "包含", "包括"],
            &["exclude", "排除", "不含", "不包括"],
        ),
        (&["best", "最好"], &["worst", "最差"]),
        (&["first"], &["last"]),
        (&["delete", "删除"], &["recover", "恢复"]),
        (&["create", "创建", "新建"], &["delete", "删除"]),
        (&["add", "添加", "新增"], &["remove", "移除", "删除"]),
        (&["install", "安装"], &["uninstall", "卸载"]),
        (
            &["enable", "开启", "开通", "启用"],
            &["disable", "关闭", "取消", "停用", "注销"],
        ),
        (&["open", "打开"], &["close", "关闭"]),
        (&["import", "导入"], &["export", "导出"]),
        (&["encode", "编码"], &["decode", "解码"]),
        (&["encrypt", "加密"], &["decrypt", "解密"]),
        (&["lock", "锁定", "冻结"], &["unlock", "解锁", "解冻"]),
        (
            &["connect", "连接", "绑定"],
            &["disconnect", "断开", "解绑"],
        ),
        (&["send", "发送", "转出"], &["receive", "接收", "转入"]),
        (&["men", "男", "男性"], &["women", "女", "女性"]),
        (&["male"], &["female"]),
        (&["还款", "还钱"], &["借款", "借钱", "贷款"]),
        (&["免费"], &["收费", "付费"]),
        (&["盈利", "赚钱"], &["亏损", "赔钱"]),
        (&["主动"], &["被动"]),
        (&["线上"], &["线下"]),
        (&["自动"], &["手动"]),
    ];

    for raw in raw_tokens {
        let lower = raw.to_ascii_lowercase();
        for (pair_idx, &(pos_list, neg_list)) in BILINGUAL_ANTONYMS.iter().enumerate() {
            let bit = 1_u64 << ((pair_idx + 1).min(62));
            if pos_list.iter().any(|&p| lower == p || raw == p) {
                res.antonym_group_mask |= bit;
                res.polarity_mask |= bit;
            } else if neg_list.iter().any(|&n| lower == n || raw == n) {
                res.antonym_group_mask |= bit;
            }
        }
    }

    res
}

// ============================================================================
// Upgrade 2.2: Local Lexical Sparse Vector & Hybrid Sparse Overlap Scoring
// ============================================================================

/// Compute local lexical sparse weights (`term -> weight`) using `jieba-rs` + code identifier
/// boosting as a zero-latency fallback when an external `/v1/embeddings` server returns Dense only.
pub fn compute_local_sparse_weights(text: &str) -> BTreeMap<String, f32> {
    let tok = tokenize_bilingual(text);
    let mut weights: BTreeMap<String, f32> = BTreeMap::new();

    for w in &tok.word_tokens {
        if w.is_empty() || is_zh_stopword(w) {
            continue;
        }
        // Longer CJK words & code identifiers carry stronger lexical specificity (IDF proxy).
        let char_len = w.chars().count();
        let boost = if tok.code_identifiers.contains(w) {
            2.4_f32
        } else if contains_cjk(w) {
            if char_len >= 3 {
                1.9
            } else if char_len == 2 {
                1.4
            } else {
                0.7
            }
        } else if char_len >= 5 {
            1.6
        } else if char_len >= 2 {
            1.1
        } else {
            0.4
        };
        *weights.entry(w.clone()).or_insert(0.0) += boost;
    }

    // L2-normalize sparse weights so dot product lies strictly in `[0.0, 1.0]`.
    let norm = weights
        .values()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        .sqrt();
    if norm > 1e-9 {
        for v in weights.values_mut() {
            *v = (*v as f64 / norm) as f32;
        }
    }
    weights
}

/// Compute normalized cosine overlap in `[0.0, 1.0]` between two sparse lexical weight maps
/// (either native `bge-m3` learned sparse weights or local `jieba-rs` fallback weights).
pub fn sparse_lexical_overlap(a: &BTreeMap<String, f32>, b: &BTreeMap<String, f32>) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 1.0;
    }
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (k, &va) in a {
        let fa = va as f64;
        na += fa * fa;
        if let Some(&vb) = b.get(k) {
            dot += fa * (vb as f64);
        }
    }
    for &vb in b.values() {
        let fb = vb as f64;
        nb += fb * fb;
    }
    if na <= 1e-12 || nb <= 1e-12 {
        0.0
    } else {
        (dot / (na.sqrt() * nb.sqrt())).clamp(0.0, 1.0)
    }
}

/// Compute character-bigram Jaccard contiguity in `[0.0, 1.0]` for Chinese texts.
pub fn char_bigram_contiguity(a: &[String], b: &[String]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 1.0;
    }
    let sa: BTreeSet<&str> = a.iter().map(String::as_str).collect();
    let sb: BTreeSet<&str> = b.iter().map(String::as_str).collect();
    let inter = sa.intersection(&sb).count();
    let union = sa.union(&sb).count().max(1);
    (inter as f64 / union as f64).clamp(0.0, 1.0)
}

/// Compute CJK character-unigram Jaccard in `[0.0, 1.0]` from extracted CJK char bigrams.
/// Returns `0.0` when either side has no CJK characters so pure-English behavior is unchanged.
pub fn cjk_char_jaccard(a_bigrams: &[String], b_bigrams: &[String]) -> f64 {
    if a_bigrams.is_empty() || b_bigrams.is_empty() {
        return 0.0;
    }
    let ca: BTreeSet<char> = a_bigrams.iter().flat_map(|bg| bg.chars()).collect();
    let cb: BTreeSet<char> = b_bigrams.iter().flat_map(|bg| bg.chars()).collect();
    let inter = ca.intersection(&cb).count();
    let union = ca.union(&cb).count().max(1);
    (inter as f64 / union as f64).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jieba_singleton_and_code_switching_tokenization_work() {
        // Singleton pointer identity proves zero per-request reload.
        let p1: *const Jieba = jieba_singleton();
        let p2: *const Jieba = jieba_singleton();
        assert_eq!(
            p1, p2,
            "Jieba must be initialized strictly once via OnceLock"
        );

        let t1 =
            tokenize_bilingual("Rust里怎么用Arc<Mutex<T>>和RwLock避免ERR_CONNECTION_REFUSED？");
        assert!(t1.code_identifiers.contains(&"rwlock".to_string()));
        assert!(t1.code_identifiers.contains(&"arc<mutex<t>>".to_string()));
        assert!(t1
            .code_identifiers
            .contains(&"err_connection_refused".to_string()));
        assert!(
            !t1.char_bigrams.is_empty(),
            "CJK char bigrams must be extracted"
        );

        // Bilingual synonym normalization: `读写锁` <-> `RwLock`, `协程` <-> `coroutine`.
        let t_zh = tokenize_bilingual("读写锁和协程的区别");
        let t_en = tokenize_bilingual("RwLock and coroutine difference");
        assert!(t_zh.word_tokens.contains(&"rwlock".to_string()));
        assert!(t_en.word_tokens.contains(&"rwlock".to_string()));
        assert!(t_zh.word_tokens.contains(&"coroutine".to_string()));
        assert!(t_en.word_tokens.contains(&"coroutine".to_string()));
    }

    #[test]
    fn chinese_numeral_and_unit_normalization_matches_equivalents_and_separates_magnitudes() {
        let q1 = extract_normalized_quantities("借1.5万怎么算利息");
        let q2 = extract_normalized_quantities("借一万五千怎么算利息");
        let q3 = extract_normalized_quantities("借15000怎么算利息");
        let q4 = extract_normalized_quantities("借1.5千怎么算利息");
        assert_eq!(q1[0].canonical_key(), "15000@plain");
        assert_eq!(q2[0].canonical_key(), "15000@plain");
        assert_eq!(q3[0].canonical_key(), "15000@plain");
        assert_eq!(q4[0].canonical_key(), "1500@plain");
        assert_ne!(q1[0].canonical_key(), q4[0].canonical_key());

        let r1 = extract_normalized_quantities("首付三成是多少");
        let r2 = extract_normalized_quantities("首付百分之三十是多少");
        let r3 = extract_normalized_quantities("首付30%是多少");
        let r4 = extract_normalized_quantities("首付七成是多少");
        assert_eq!(r1[0].canonical_key(), "0.3@ratio");
        assert_eq!(r2[0].canonical_key(), "0.3@ratio");
        assert_eq!(r3[0].canonical_key(), "0.3@ratio");
        assert_eq!(r4[0].canonical_key(), "0.7@ratio");

        let m1 = extract_normalized_quantities("额度翻两倍");
        let m2 = extract_normalized_quantities("额度翻2倍");
        assert_eq!(m1[0].canonical_key(), "2@mult");
        assert_eq!(m2[0].canonical_key(), "2@mult");

        let h1 = extract_normalized_quantities("只需要一半费用");
        assert_eq!(h1[0].canonical_key(), "0.5@ratio");

        let t1 = extract_normalized_quantities("半小时能到账吗");
        let t2 = extract_normalized_quantities("30分钟能到账吗");
        assert_eq!(t1[0].canonical_key(), "30@min");
        assert_eq!(t2[0].canonical_key(), "30@min");

        let c1 = extract_normalized_quantities("额度三千元够吗");
        let c2 = extract_normalized_quantities("额度三万元够吗");
        assert_eq!(c1[0].canonical_key(), "3000@cny");
        assert_eq!(c2[0].canonical_key(), "30000@cny");
        assert_ne!(c1[0].canonical_key(), c2[0].canonical_key());

        let u1 = extract_normalized_quantities("价值100美元的新钱包");
        let u2 = extract_normalized_quantities("价值九十六美元的新鞋");
        let u3 = extract_normalized_quantities("预算50欧元够吗");
        assert_eq!(u1[0].canonical_key(), "100@usd");
        assert_eq!(u2[0].canonical_key(), "96@usd");
        assert_eq!(u3[0].canonical_key(), "50@eur");

        // Non-numeric Chinese idioms must NOT emit spurious numbers.
        let idiom = extract_normalized_quantities("帮我看一下怎么一起开通");
        assert!(idiom.is_empty(), "got spurious quantities: {idiom:?}");
    }

    #[test]
    fn double_negation_cancellation_and_exclusion_constraints_work() {
        let t_pos = tokenize_bilingual("这个账户可以提前还款吗");
        let p_pos = analyze_bilingual_polarity("这个账户可以提前还款吗", &t_pos.raw_tokens);
        assert!(!p_pos.negated);

        let t_dn = tokenize_bilingual("这个账户并非不能提前还款");
        let p_dn = analyze_bilingual_polarity("这个账户并非不能提前还款", &t_dn.raw_tokens);
        assert_eq!(p_dn.double_negations_resolved, 1);
        assert!(
            !p_dn.negated,
            "double negation 并非不能 must cancel to affirmative"
        );

        let t_neg = tokenize_bilingual("这个账户不能提前还款");
        let p_neg = analyze_bilingual_polarity("这个账户不能提前还款", &t_neg.raw_tokens);
        assert!(p_neg.negated, "single negation 不能 must flip polarity");

        // A-not-A neutral interrogative (`能不能`) must align with affirmative `可以...吗`.
        let t_ana = tokenize_bilingual("这个账户能不能提前还款");
        let p_ana = analyze_bilingual_polarity("这个账户能不能提前还款", &t_ana.raw_tokens);
        assert!(
            !p_ana.negated,
            "A-not-A question 能不能 must not be treated as negation"
        );

        // Exclusion / conditional clause extraction.
        let t_exc = tokenize_bilingual("除了VIP用户以外都可以免手续费");
        let p_exc = analyze_bilingual_polarity("除了VIP用户以外都可以免手续费", &t_exc.raw_tokens);
        assert!(!p_exc.exclusion_clauses.is_empty());

        // Neutral compounds like 未来/不仅/不断 must NOT trigger spurious negation.
        for neutral_q in [
            "未来分布式架构发展趋势是什么",
            "不仅支持双语而且不断优化吞吐",
        ] {
            let tok = tokenize_bilingual(neutral_q);
            let pol = analyze_bilingual_polarity(neutral_q, &tok.raw_tokens);
            assert!(
                !pol.negated,
                "neutral compound in '{neutral_q}' must not flip negation"
            );
        }

        // Directional budget phrasing 以上 vs 以内 must separate antonym bits.
        let tok_above = tokenize_bilingual("500 元以上怎么审批");
        let tok_within = tokenize_bilingual("500 元以内怎么审批");
        let pol_above = analyze_bilingual_polarity("500 元以上怎么审批", &tok_above.raw_tokens);
        let pol_within = analyze_bilingual_polarity("500 元以内怎么审批", &tok_within.raw_tokens);
        assert_ne!(pol_above.polarity_mask, pol_within.polarity_mask);
    }
}
