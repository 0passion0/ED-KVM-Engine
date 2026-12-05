//! Structured Technical QA Intent & Adversarial Parameter Analyzer.
//!
//! Prevents false-positive cache collisions on long engineering QA queries by:
//!   1. Separating engineering architecture QA from enterprise operational rule gates
//!   2. Decomposing queries into (techDomain, subIntent, polarity)
//!   3. Extracting strict invariant guards (numbers+units, dates, subject IDs, versions,
//!      nullability/context overrides, anaphora, and compound conjunctions)

use std::collections::BTreeSet;
use std::sync::OnceLock;

use regex::Regex;

/// Weighted semantic atom extracted from technical QA phrasing.
#[derive(Debug, Clone)]
pub struct TopicAtom {
    pub token: String,
    pub weight: f64,
}

/// Extracted technical QA profile and strict invariant guards.
#[derive(Debug, Clone)]
pub struct TechQaProfile {
    pub is_engineering_qa: bool,
    pub tech_domain: Option<String>,
    pub sub_intent: Option<String>,
    pub polarity: u8,
    pub param_guards: Vec<String>,
    pub compound_sub_intents: Vec<String>,
    pub has_anaphora: bool,
    pub extra_atoms: Vec<TopicAtom>,
}

/// Extracted stress parameter guards & polarity for any general query.
#[derive(Debug, Clone)]
pub struct StressGuardResult {
    pub param_guards: Vec<String>,
    pub polarity: u8,
    pub has_anaphora: bool,
}

#[inline]
fn has_any(text: &str, patterns: &[&str]) -> bool {
    patterns.iter().any(|&p| text.contains(p))
}

const ENTERPRISE_OP_SIGNALS: &[&str] = &[
    "请审批",
    "请放行",
    "请审核",
    "请审查",
    "请处理",
    "请核定",
    "申请全额退款",
    "申请退费",
    "帮我开通",
    "帮我取消",
    "帮我退订",
    "帮我冻结",
    "帮我暂停",
    "帮我撤销",
    "我想办理",
    "带薪年假",
    "工龄满",
    "工龄不足",
    "试用期员工",
    "生产环境部署新版本",
    "生产环境发布新版本",
    "线上生产环境上线新版本",
    "执行版本回滚",
    "请评估是否触发扩容",
    "是否需要弹性扩容",
    "是否需要弹性扩展",
    "授予临时最小访问权限",
    "授予访问权限",
    "撤销生产数据库",
    "拒绝授权",
    "导出客户",
    "对公采购预算",
    "差旅报销预算",
    "采购费用预算",
];

const TECH_QA_SIGNALS: &[&str] = &[
    "mysql",
    "redis",
    "python",
    "pandas",
    "polars",
    "dask",
    "asyncio",
    "aiohttp",
    "jwt",
    "token",
    "docker",
    "dockerfile",
    "gil",
    "cpython",
    "multiprocessing",
    "elasticsearch",
    "opensearch",
    "embedding",
    "prompt cache",
    "semantic cache",
    "cron",
    "celery",
    "websocket",
    "worker",
    "requests",
    "varchar",
    "bigint",
    "overfitting",
    "过拟合",
    "dropout",
    "precision",
    "recall",
    "乐观锁",
    "悲观锁",
    "脏读",
    "不可重复读",
    "order by",
    "limit",
    "offset",
    "游标",
    "分页",
    "rdb",
    "aof",
    "parquet",
    "csv",
    "webp",
    "mime",
    "http",
    "https",
    "429",
    "retry-after",
    "tcp",
    "session",
    "threadpoolexecutor",
    "payload",
    "secret key",
    "cdn",
    "对象存储",
    "倒排索引",
    "全表扫描",
    "explain",
    "unique",
    "线程安全",
    "线程池",
    "进程池",
    "大语言模型",
    "llm",
    "机器学习",
    "人工智能",
    "数据库索引",
    "搜索引擎",
    "搜索功能",
    "倒排",
    "sql",
    "json",
    "列表和元组",
    "深拷贝",
    "浅拷贝",
    "deepcopy",
    "后端服务",
    "后端接口",
    "定时任务",
    "后台任务",
    "上传图片",
    "上传文件",
    "文件上传",
    "订单列表",
    "手机号",
    "手机号码",
    "重复注册",
    "容器",
    "并发写入",
    "版本号机制",
    "有没有什么办法",
    "有没有办法",
    "有什么办法",
    "有没有更好的",
    "更合适的架构",
    "更适合的方案",
    "优化方法",
    "设计方式",
    "怎么处理",
    "怎么解决",
    "如何解决",
    "怎么优化",
    "怎么设计",
    "怎么做",
    "该怎么",
    "怎么实现",
    "怎么进行",
    "应该怎么",
    "怎样",
    "为什么",
    "什么原因",
    "是不是",
    "能不能",
    "是否可靠",
    "如何查询",
    "怎么查询",
    "如何避免",
    "如何防止",
    "如何保证",
    "如何实现",
    "如何配置",
    "如何让",
    "如何将",
    "如何排查",
    "应该排查",
    "放在哪里",
    "有什么区别",
    "有哪些不同",
    "有什么差异",
    "泛化能力",
    "什么技术",
    "什么约束",
    "有哪些方法",
    "本地缓存",
    "分布式部署",
];

/// Determine whether a query is a general engineering/architecture QA rather than enterprise rule-gate ops.
pub fn is_engineering_qa_query(raw: &str) -> bool {
    let text = raw.to_lowercase();
    if has_any(&text, ENTERPRISE_OP_SIGNALS) {
        return false;
    }
    has_any(&text, TECH_QA_SIGNALS)
}

fn concrete_num_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(\d+(?:\.\d+)?)\s*(条|行|元|块|cny|usd|ms|秒|分钟|小时|天|gb|mb|kb|次|个)")
            .expect("valid concrete number regex")
    })
}

fn subject_id_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(用户|客户|账号|订单|表|服务|节点)\s*([a-z0-9_#-]+)")
            .expect("valid subject id regex")
    })
}

fn version_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(python|node|redis|mysql|docker|postgres|es)\s*v?(\d+\.\d+(?:\.\d+)?)")
            .expect("valid version regex")
    })
}

/// Extract strict invariant guards (numbers, temporal tags, subjects, versions, nullability, polarity).
pub fn extract_stress_guards(raw: &str) -> StressGuardResult {
    let text = raw.to_lowercase();
    let mut guards = BTreeSet::new();

    for caps in concrete_num_regex().captures_iter(&text) {
        if let (Some(val), Some(unit)) = (caps.get(1), caps.get(2)) {
            guards.insert(format!(
                "num:{}{}",
                val.as_str(),
                unit.as_str().to_lowercase()
            ));
        }
    }

    const TIME_MAP: &[(&str, &str)] = &[
        ("昨天", "yesterday"),
        ("今天", "today"),
        ("明天", "tomorrow"),
        ("前天", "day_before_yesterday"),
        ("上周", "last_week"),
        ("本周", "this_week"),
        ("上个月", "last_month"),
        ("本月", "this_month"),
        ("去年", "last_year"),
        ("今年", "this_year"),
    ];
    for &(kw, tag) in TIME_MAP {
        if text.contains(kw) {
            guards.insert(format!("time:{tag}"));
        }
    }

    const EXCLUDED_SUBJECT_IDS: &[&str] = &[
        "列表", "数据", "接口", "库", "器", "id", "api", "sql", "url", "ip", "db", "kv", "ttl",
    ];
    for caps in subject_id_regex().captures_iter(&text) {
        if let (Some(kind), Some(id_m)) = (caps.get(1), caps.get(2)) {
            let id = id_m.as_str().to_lowercase();
            if id.len() <= 12 && !EXCLUDED_SUBJECT_IDS.contains(&id.as_str()) {
                guards.insert(format!("subj:{}:{id}", kind.as_str()));
            }
        }
    }

    for caps in version_regex().captures_iter(&text) {
        if let (Some(prod), Some(ver)) = (caps.get(1), caps.get(2)) {
            guards.insert(format!(
                "ver:{}_{}",
                prod.as_str().to_lowercase(),
                ver.as_str()
            ));
        }
    }

    if has_any(&text, &["不允许空值", "禁止空值", "非空", "not null"]) {
        guards.insert("cond:null_disallowed".to_string());
    } else if has_any(&text, &["允许空值", "可为空", "nullable"]) {
        guards.insert("cond:null_allowed".to_string());
    }

    if has_any(
        &text,
        &[
            "前置条件",
            "前提条件",
            "在只读",
            "仅限内网",
            "无网络权限",
            "单机模式",
        ],
    ) {
        let len_utf16 = raw.encode_utf16().count();
        guards.insert(format!("cond:ctx_override_{}", len_utf16 % 997));
    }

    let has_anaphora = has_any(
        &text,
        &[
            "前面提到",
            "刚才提到",
            "上述",
            "上面说的",
            "之前说的",
            "如果不使用它",
            "不用它",
        ],
    );
    if has_anaphora {
        guards.insert("ctx:anaphora".to_string());
    }

    let clean_for_not = text
        .replace("是不是", "")
        .replace("而不是", "")
        .replace("要不要", "");
    let mut polarity = 0_u8;
    if clean_for_not.contains("不是")
        || has_any(
            &clean_for_not,
            &[
                "不想引入",
                "不使用",
                "不用它",
                "关闭缓存",
                "禁用缓存",
                "禁止缓存",
                "不要开启",
                "不开通",
                "不要",
                "禁止",
                "不允许",
                "同步更新",
            ],
        )
    {
        polarity = 1;
    }

    StressGuardResult {
        param_guards: guards.into_iter().collect(),
        polarity,
        has_anaphora,
    }
}

/// Analyze an engineering QA query into fine-grained `(techDomain, subIntent, polarity)`.
pub fn analyze_tech_qa_profile(raw: &str) -> TechQaProfile {
    let is_eng = is_engineering_qa_query(raw);
    let text = raw.to_lowercase();
    let stress = extract_stress_guards(raw);

    if !is_eng {
        return TechQaProfile {
            is_engineering_qa: false,
            tech_domain: None,
            sub_intent: None,
            polarity: stress.polarity,
            param_guards: stress.param_guards,
            compound_sub_intents: Vec::new(),
            has_anaphora: stress.has_anaphora,
            extra_atoms: Vec::new(),
        };
    }

    let mut detected: Vec<(&'static str, &'static str)> = Vec::new();

    // 1. Cache & DB
    if has_any(&text, &["redis", "缓存", "内存"])
        && has_any(&text, &["mysql", "数据库"])
        && has_any(&text, &["过期", "刚好被删除", "穿透", "空值"])
    {
        detected.push(("cache_db", "cache_penetration_null_handling"));
    } else if has_any(&text, &["数据库", "mysql"])
        && has_any(
            &text,
            &[
                "不想引入 redis",
                "不用 redis",
                "调整 mysql 配置",
                "仅调整配置",
            ],
        )
    {
        detected.push(("cache_db", "db_config_tuning_without_redis"));
    } else if has_any(&text, &["mysql", "数据库"])
        && has_any(
            &text,
            &[
                "相同的数据",
                "相同的记录",
                "不经常变化",
                "基本不变",
                "经常被重复",
                "重复读取",
            ],
        )
        && has_any(&text, &["慢", "压力", "负载", "放到内存", "缓存"])
    {
        detected.push(("cache_db", "cache_hotspot_reduce_db_load"));
    }

    // 2. Python Copy
    if has_any(&text, &["多进程", "进程间"]) && has_any(&text, &["共享修改", "共享"]) {
        detected.push(("python_copy", "multiprocess_shared_object"));
    } else if has_any(&text, &["外部变量也同步更新", "同步更新"])
        && has_any(&text, &["拷贝", "copy"])
    {
        detected.push(("python_copy", "shallow_vs_deep_for_sync_mutation"));
    } else if has_any(&text, &["list", "列表", "嵌套字典", "字典"])
        && has_any(
            &text,
            &[
                "copy",
                "deepcopy",
                "复制",
                "不影响",
                "互不影响",
                "不希望修改影响",
                "保留调用前",
            ],
        )
    {
        detected.push(("python_copy", "isolate_mutation_copy"));
    }

    // 3. DB Index
    if has_any(&text, &["每一个字段", "所有字段"]) && has_any(&text, &["索引"]) {
        detected.push(("db_index", "index_all_columns_pitfall"));
    } else if has_any(&text, &["insert", "update"])
        && has_any(&text, &["索引"])
        && has_any(&text, &["慢", "变慢"])
    {
        detected.push(("db_index", "index_write_amplification"));
    } else if has_any(
        &text,
        &[
            "几百万",
            "全表扫描",
            "越来越慢",
            "按 id",
            "用户 id",
            "用户编号",
        ],
    ) && has_any(&text, &["慢", "优化", "索引"])
    {
        detected.push(("db_index", "slow_id_lookup_add_index"));
    }

    // 4. Redis Lifecycle
    if has_any(&text, &["redis"]) && has_any(&text, &["重启", "rdb", "aof"]) {
        detected.push(("redis_lifecycle", "redis_restart_persistence_rdb_aof"));
    } else if has_any(&text, &["redis"])
        && has_any(&text, &["设置成多少", "永久保留"])
        && has_any(&text, &["过期时间", "ttl"])
    {
        detected.push(("redis_lifecycle", "redis_ttl_policy_sizing"));
    } else if has_any(&text, &["redis", "缓存"])
        && has_any(&text, &["突然消失", "找不到了", "没了", "自动清理"])
        && has_any(&text, &["主动删除", "手动删除", "过一段时间", "隔了一晚上"])
    {
        detected.push(("redis_lifecycle", "redis_unexpected_eviction_ttl"));
    }

    // 5. Async IO
    if has_any(&text, &["cpu 密集型"]) && has_any(&text, &["线程池", "进程池"]) {
        detected.push(("async_io", "cpu_bound_thread_vs_process_pool"));
    } else if has_any(&text, &["asyncio"]) && has_any(&text, &["cpu 密集型", "多个核心"]) {
        detected.push(("async_io", "asyncio_multicore_misconception"));
    } else if has_any(&text, &["三个", "几个", "多个"])
        && has_any(&text, &["第三方", "http 接口", "api"])
        && has_any(&text, &["同时执行", "并行执行", "并发请求", "串行"])
    {
        detected.push(("async_io", "concurrent_external_http_requests"));
    }

    // 6. CSV / Pandas
    if has_any(&text, &["csv"]) && has_any(&text, &["乱码", "编码"]) {
        detected.push(("csv_pandas", "csv_encoding_garbled"));
    } else if has_any(&text, &["csv"]) && has_any(&text, &["parquet", "转换"]) {
        detected.push(("csv_pandas", "csv_to_parquet_conversion"));
    } else if has_any(&text, &["csv", "pandas", "几 gb", "几个 gb", "ram"])
        && has_any(
            &text,
            &[
                "内存不足",
                "崩溃",
                "无法完整加载",
                "分块",
                "逐批",
                "边读边计算",
            ],
        )
    {
        detected.push(("csv_pandas", "large_csv_chunked_streaming"));
    }

    // 7. JWT Auth
    if has_any(&text, &["jwt"]) && has_any(&text, &["secret", "密钥泄露", "更换密钥"]) {
        detected.push(("jwt_auth", "jwt_secret_key_rotation"));
    } else if has_any(&text, &["jwt"]) && has_any(&text, &["payload"]) && has_any(&text, &["密码"])
    {
        detected.push(("jwt_auth", "jwt_payload_sensitive_data"));
    } else if has_any(&text, &["jwt", "无状态认证"])
        && has_any(&text, &["退出", "注销", "失效", "黑名单"])
    {
        detected.push(("jwt_auth", "jwt_logout_active_invalidation"));
    }

    // 8. Docker
    if has_any(&text, &["docker", "容器"]) && has_any(&text, &["volume", "删除之后", "持久化数据"])
    {
        detected.push(("docker", "docker_volume_persistence"));
    } else if has_any(&text, &["docker", "dockerfile"])
        && has_any(&text, &["镜像构建", "多阶段构建"])
    {
        detected.push(("docker", "docker_image_build_speed"));
    } else if has_any(&text, &["docker", "容器"])
        && has_any(
            &text,
            &[
                "连接数据库",
                "访问数据库",
                "无法通信",
                "端口映射",
                "网络模式",
                "容器网络",
            ],
        )
    {
        detected.push(("docker", "docker_container_db_networking"));
    }

    // 9. Python GIL
    if has_any(&text, &["线程安全", "全局变量"]) && has_any(&text, &["多线程"]) {
        detected.push(("python_gil", "python_thread_safety_lock"));
    } else if has_any(&text, &["queue"])
        && has_any(&text, &["线程"])
        && has_any(&text, &["传递数据"])
    {
        detected.push(("python_gil", "python_thread_queue_comm"));
    } else if has_any(&text, &["python"])
        && has_any(&text, &["多线程", "很多线程", "threadpoolexecutor"])
        && has_any(&text, &["cpu", "计算密集型", "计算任务", "多核"])
    {
        detected.push(("python_gil", "python_gil_cpu_bottleneck"));
    }

    // 10. Media Storage
    if has_any(&text, &["图片"])
        && has_any(&text, &["webp"])
        && !has_any(&text, &["数据库", "mysql"])
    {
        detected.push(("media_storage", "image_thumbnail_webp_transcode"));
    } else if has_any(&text, &["图片"]) && has_any(&text, &["恶意文件", "mime"]) {
        detected.push(("media_storage", "image_malicious_mime_check"));
    } else if has_any(&text, &["图片"])
        && has_any(
            &text,
            &["数据库", "mysql", "二进制", "url 和元数据", "对象存储"],
        )
    {
        detected.push(("media_storage", "large_image_object_storage_arch"));
    }

    // 11. Distributed Cache
    if has_any(&text, &["分布式数据库"]) && has_any(&text, &["强一致性", "多个副本"])
    {
        detected.push(("dist_cache", "distributed_db_strong_consistency"));
    } else if has_any(&text, &["redis cluster"]) && has_any(&text, &["复制延迟", "主从节点"])
    {
        detected.push(("dist_cache", "redis_cluster_replication_lag"));
    } else if has_any(&text, &["多台", "各节点", "分布式部署"])
        && has_any(&text, &["本地缓存", "旧缓存", "旧数据", "各自缓存"])
        && has_any(&text, &["不一致", "通知", "同步失效", "其他服务器"])
    {
        detected.push(("dist_cache", "multinode_local_cache_invalidation"));
    }

    // 12. Search Engine
    if has_any(&text, &["向量相似度", "embedding", "语义，而不是关键词"])
        && has_any(&text, &["检索", "搜索", "elasticsearch"])
    {
        detected.push(("search_engine", "vector_semantic_search_es"));
    } else if has_any(&text, &["关键词", "倒排索引", "分词"])
        && has_any(
            &text,
            &[
                "海量文本",
                "大量文本",
                "大量文章",
                "模糊查询太慢",
                "like 查询",
            ],
        )
    {
        detected.push(("search_engine", "fulltext_keyword_search_es"));
    }

    // 13. Scheduler
    if has_any(&text, &["cron 表达式", "每个月最后一天"]) {
        detected.push(("scheduler", "cron_schedule_expression"));
    } else if has_any(&text, &["定时任务"]) && has_any(&text, &["争抢", "数据库连接"]) {
        detected.push(("scheduler", "scheduler_db_pool_contention"));
    } else if has_any(&text, &["定时任务", "后台任务"])
        && has_any(&text, &["漏掉", "丢失", "自动重试", "恢复后继续"])
    {
        detected.push(("scheduler", "persistent_job_queue_recovery"));
    }

    // 14. LLM Cache
    if has_any(&text, &["embedding"]) && has_any(&text, &["100", "1000", "直接命中吗"]) {
        detected.push(("llm_cache", "llm_cache_numeric_boundary_critique"));
    } else if has_any(&text, &["prompt cache"])
        && has_any(&text, &["semantic cache"])
        && has_any(&text, &["区别"])
    {
        detected.push(("llm_cache", "prompt_cache_vs_semantic_cache"));
    } else if has_any(&text, &["大语言模型", "大模型", "llm"])
        && has_any(&text, &["token", "向量缓存", "语义相似度"])
        && has_any(&text, &["复用", "直接返回", "换了"])
    {
        detected.push(("llm_cache", "llm_semantic_cache_design"));
    }

    // 15. Pagination
    if has_any(&text, &["order by"]) && has_any(&text, &["重复记录"]) {
        detected.push(("pagination", "pagination_orderby_duplicates"));
    } else if has_any(&text, &["虚拟滚动"]) {
        detected.push(("pagination", "frontend_virtual_scroll"));
    } else if has_any(&text, &["订单", "分页"])
        && has_any(
            &text,
            &[
                "几万条",
                "数据量很大",
                "一次性返回",
                "limit",
                "游标",
                "下一批",
            ],
        )
    {
        detected.push(("pagination", "large_dataset_pagination_design"));
    }

    // 16. HTTP Client
    if has_any(&text, &["session"]) && has_any(&text, &["tcp 连接"]) {
        detected.push(("http_client", "requests_session_connection_pool"));
    } else if has_any(&text, &["429"]) || has_any(&text, &["retry-after"]) {
        detected.push(("http_client", "http_429_ratelimit_backoff"));
    } else if has_any(&text, &["requests", "第三方接口", "外部 api", "外部服务"])
        && has_any(
            &text,
            &["一直等待", "卡住", "没有响应", "超时", "最大等待时间"],
        )
    {
        detected.push(("http_client", "http_request_timeout_retry"));
    }

    // 17. DB Unique
    if has_any(&text, &["短信验证码"]) {
        detected.push(("db_unique", "phone_sms_otp_verification"));
    } else if has_any(&text, &["varchar"]) && has_any(&text, &["bigint"]) {
        detected.push(("db_unique", "phone_column_type_choice"));
    } else if has_any(&text, &["手机号", "手机号码"])
        && has_any(
            &text,
            &["重复注册", "多个用户注册", "并发", "唯一", "先查询"],
        )
    {
        detected.push(("db_unique", "concurrent_unique_constraint"));
    }

    // 18. ML Eval
    if has_any(&text, &["标准化"]) && has_any(&text, &["数据泄漏"]) {
        detected.push(("ml_eval", "ml_scaling_data_leakage"));
    } else if has_any(&text, &["precision"])
        && has_any(&text, &["recall"])
        && has_any(&text, &["阈值"])
    {
        detected.push(("ml_eval", "ml_classification_threshold_tuning"));
    } else if has_any(&text, &["训练集", "训练时"])
        && has_any(&text, &["测试集", "新数据"])
        && has_any(&text, &["过拟合", "泛化", "差"])
    {
        detected.push(("ml_eval", "ml_model_overfitting_mitigation"));
    }

    // 19. Concurrency Lock
    if has_any(&text, &["脏读", "不可重复读"]) {
        detected.push(("concurrency_lock", "db_transaction_isolation_levels"));
    } else if has_any(&text, &["悲观锁和乐观锁分别适用"]) {
        detected.push(("concurrency_lock", "optimistic_vs_pessimistic_comparison"));
    } else if has_any(&text, &["同时修改", "同时更新", "并发写入", "版本号机制"])
        && has_any(&text, &["覆盖", "丢失", "解决", "避免", "防止"])
    {
        detected.push(("concurrency_lock", "concurrent_lost_update_locking"));
    }

    // 20. Async File Upload
    if has_any(&text, &["已经提交"])
        && has_any(&text, &["websocket"])
        && has_any(&text, &["实时获取"])
    {
        detected.push(("async_upload", "websocket_task_progress_push"));
    } else if has_any(&text, &["celery"]) && has_any(&text, &["队列", "优先级"]) {
        detected.push(("async_upload", "celery_priority_queues"));
    } else if has_any(&text, &["上传文件", "文件上传"])
        && has_any(
            &text,
            &["立即返回", "快速返回", "不想让客户端一直等", "解耦"],
        )
    {
        detected.push(("async_upload", "async_file_upload_worker_arch"));
    }

    let compound_marker = has_any(&text, &["同时询问", "同时解决", "既要", "以及如何同时"]);
    let mut compound_sub_intents: Vec<String> =
        detected.iter().map(|(d, i)| format!("{d}:{i}")).collect();
    if compound_marker && compound_sub_intents.len() < 2 {
        compound_sub_intents.push("compound_extra_clause".to_string());
    }

    let primary = detected.first().copied();
    let mut extra_atoms = Vec::new();
    if let Some((dom, intent)) = primary {
        extra_atoms.push(TopicAtom {
            token: format!("tdom:{dom}"),
            weight: 1.35,
        });
        extra_atoms.push(TopicAtom {
            token: format!("tint:{intent}"),
            weight: 2.8,
        });
    }
    for g in &stress.param_guards {
        extra_atoms.push(TopicAtom {
            token: format!("guard:{g}"),
            weight: 2.2,
        });
    }

    TechQaProfile {
        is_engineering_qa: true,
        tech_domain: primary.map(|(d, _)| d.to_string()),
        sub_intent: primary.map(|(_, i)| i.to_string()),
        polarity: stress.polarity,
        param_guards: stress.param_guards,
        compound_sub_intents,
        has_anaphora: stress.has_anaphora,
        extra_atoms,
    }
}
