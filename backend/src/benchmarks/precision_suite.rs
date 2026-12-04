//! 100-Case Precision / Recall / F1 Production Semantic Cache Evaluation Suite
//! + 10-Case Adversarial Parameter / Context / Compound Stress Pack.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::adapters::{AtomicJsonCheckpointStore, CompositeOracleAdapter, ReqwestSlmRenderer};
use crate::benchmarks::cosine_baseline::CosineSemanticCacheBaseline;
use crate::benchmarks::qa_eval::QaPairInput;
use crate::core::fhrr::FhrrEncoder;
use crate::domain::{round_n, DecoderMode, EdkvmConfig, EdkvmResult, OracleProvider, RouteTier};
use crate::pipeline::{EdkvmEngine, ProcessQueryOptions};

/// Evaluation slice tag within the 100+10 Precision/Recall/F1 suite.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrecisionCaseGroup {
    Original,
    SemanticEquivalent,
    HardNegative,
    ProductionStress,
}

/// Binary confusion matrix metrics matching exact JSON wire schema.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConfusionMetrics {
    pub tp: usize,
    pub fp: usize,
    pub tn: usize,
    #[serde(rename = "fn")]
    pub fn_count: usize,
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
    pub false_positive_rate: f64,
    pub accuracy: f64,
}

/// Per-case comparison row in `PrecisionBenchmarkReport`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PrecisionCaseDetail {
    pub index: usize,
    pub group: PrecisionCaseGroup,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stress_type: Option<String>,
    pub question: String,
    pub expected_hit: bool,
    pub cosine_sim: f64,
    pub cosine_hit: bool,
    pub cosine_outcome: String,
    pub edkvm_route: RouteTier,
    pub edkvm_hit: bool,
    pub edkvm_matched_expected_topic: bool,
    pub edkvm_outcome: String,
    pub edkvm_holo_sim: f64,
    pub edkvm_response: String,
}

/// Per-group hit and accuracy stats.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GroupHitSummary {
    pub total: usize,
    pub hit_count: usize,
    pub correct_rate: f64,
}

/// Low-threshold baseline summary.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CosineLowSummary {
    pub threshold: f64,
    pub core: ConfusionMetrics,
    pub stress_false_positives: usize,
    pub by_group: BTreeMap<PrecisionCaseGroup, GroupHitSummary>,
}

/// High-threshold baseline summary.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CosineHighSummary {
    pub threshold: f64,
    pub core: ConfusionMetrics,
    pub stress_false_positives: usize,
}

/// ED-KVM precision/recall/stress summary.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EdkvmPrecisionSummary {
    pub core: ConfusionMetrics,
    pub stress_false_positives: usize,
    pub stress_defense_rate: f64,
    pub token_savings_ratio: f64,
    pub avg_latency_ms: f64,
    pub by_group: BTreeMap<PrecisionCaseGroup, GroupHitSummary>,
}

/// Full 100-case Precision/Recall/F1 + 10-case stress benchmark report.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PrecisionBenchmarkReport {
    pub seed_count: usize,
    pub core_total: usize,
    pub stress_total: usize,
    pub duration_ms: f64,
    pub cosine_low_thresh: CosineLowSummary,
    pub cosine_high_thresh: CosineHighSummary,
    pub edkvm: EdkvmPrecisionSummary,
    pub cases: Vec<PrecisionCaseDetail>,
    pub stress_cases: Vec<PrecisionCaseDetail>,
}

/// Production stress attack scenario pair.
#[derive(Debug, Clone)]
pub struct StressPair {
    pub stress_type: &'static str,
    pub base_question: &'static str,
    pub base_answer: &'static str,
    pub adversarial_question: &'static str,
}

/// 20 long engineering QA knowledge seeds.
pub fn long_engineering_qa_list() -> Vec<QaPairInput> {
    vec![
        QaPairInput {
            question: "我最近在开发一个 Python 后端服务，发现每次用户请求都需要从 MySQL 查询相同的数据，导致接口响应比较慢。如果这些数据并不经常变化，但是访问频率很高，有没有什么办法减少数据库压力？".into(),
            answer: "可以使用 Redis 缓存热点数据。首次请求时从 MySQL 查询数据并写入 Redis，后续请求优先从 Redis 获取。需要合理设置过期时间，并根据业务需求处理缓存更新和一致性问题。".into(),
        },
        QaPairInput {
            question: "我的 Python 程序中有一个列表，里面存储了用户信息。我希望在函数内部修改这个列表，但是不希望修改影响到函数外部的原始列表，应该怎么处理？".into(),
            answer: "可以在传入函数之前使用 list.copy() 或 copy.deepcopy() 创建副本。对于嵌套列表或包含可变对象的复杂结构，应使用 copy.deepcopy()。".into(),
        },
        QaPairInput {
            question: "最近数据库查询越来越慢，尤其是数据量达到几百万条以后，即使只是根据用户 ID 查询一条记录，也需要花费比较长的时间。除了增加服务器配置之外，还有什么优化方法？".into(),
            answer: "可以为用户 ID 字段建立合适的索引，并通过 EXPLAIN 分析执行计划。同时检查索引选择性、SQL 写法以及是否存在全表扫描。".into(),
        },
        QaPairInput {
            question: "我在使用 Redis 的时候遇到了一个问题，缓存中明明存储了数据，但是过一段时间之后数据突然消失了。我没有主动删除它，这种情况可能是什么原因造成的？".into(),
            answer: "可能是设置了过期时间、触发了内存淘汰策略、执行了删除操作，或者 Redis 实例发生了数据恢复等情况。可以通过 TTL、INFO 和相关日志排查。".into(),
        },
        QaPairInput {
            question: "现在有一个接口需要同时请求三个第三方服务才能返回完整结果，其中一个服务响应特别慢，导致整个接口都要等待。有没有办法让三个请求同时执行，而不是一个接一个执行？".into(),
            answer: "可以使用 Python asyncio 和 aiohttp 等异步工具并发请求多个服务，最后通过 asyncio.gather() 收集结果，并设置超时和异常处理。".into(),
        },
        QaPairInput {
            question: "我有一个特别大的 CSV 文件，大概几个 GB，直接使用 pandas.read_csv() 加载会导致内存不足。但是我又需要对里面的数据进行统计分析，有没有不需要一次性加载全部数据的方法？".into(),
            answer: "可以使用 pandas.read_csv() 的 chunksize 参数分块读取数据，逐块进行统计并累积结果。也可以考虑 Polars、Dask 等工具。".into(),
        },
        QaPairInput {
            question: "我现在有一个 Web 服务，使用 JWT 作为用户身份验证方式。用户退出登录以后，之前签发的 Token 在过期之前仍然可以使用，这样是否存在安全问题？应该怎么解决？".into(),
            answer: "JWT 默认是无状态的，服务端不会自动感知用户退出。可以使用短生命周期 Access Token、Refresh Token 轮换机制，以及 Redis 黑名单或 Token 版本机制实现主动失效。".into(),
        },
        QaPairInput {
            question: "我的 Docker 容器在本地运行正常，但是部署到服务器之后，程序无法连接数据库。数据库本身是正常的，可能是容器网络配置的问题吗？".into(),
            answer: "可能是容器网络、数据库监听地址、防火墙、端口映射或连接配置导致的。应检查容器网络、数据库访问地址、端口开放情况和 DNS 解析。".into(),
        },
        QaPairInput {
            question: "在 Python 中使用多线程处理任务时，我发现 CPU 使用率并没有明显提升，尤其是一些计算密集型任务。是不是 Python 的线程存在什么限制？".into(),
            answer: "在常见的 CPython 实现中，GIL 会限制多个线程同时执行 Python 字节码，因此 CPU 密集型任务可以考虑 multiprocessing 或其他释放 GIL 的计算库。".into(),
        },
        QaPairInput {
            question: "我想设计一个接口，用户可以上传图片，但是上传的图片可能非常大。如果直接把原图保存到数据库，会不会影响性能？有什么更合适的架构？".into(),
            answer: "建议将图片存储在对象存储或文件存储系统中，数据库仅保存文件地址、元数据和关联信息。必要时增加图片压缩、缩略图和 CDN。".into(),
        },
        QaPairInput {
            question: "我的服务部署在多台服务器上，每台服务器都有自己的本地缓存。当用户修改一条数据之后，其他服务器上的缓存可能仍然是旧数据。这个问题应该怎么解决？".into(),
            answer: "可以使用 Redis 等集中式缓存，或者通过消息队列、发布订阅机制进行缓存失效通知。还应设计合理的一致性策略。".into(),
        },
        QaPairInput {
            question: "我正在开发一个搜索功能，用户输入几个关键词之后，需要从大量文本中找出最相关的内容。单纯使用 SQL 的 LIKE 查询感觉效率不够，有没有更适合的方案？".into(),
            answer: "可以使用 Elasticsearch 或 OpenSearch 等全文搜索引擎，利用倒排索引、分词和相关性评分提高检索能力。".into(),
        },
        QaPairInput {
            question: "我有一个定时任务，每天凌晨执行一次，但是有时候服务器重启或者程序异常，任务就会漏掉。如何保证任务不会因为服务暂时不可用而永久丢失？".into(),
            answer: "可以使用持久化任务队列或调度系统，记录任务执行状态，并实现失败重试、任务恢复和幂等处理。".into(),
        },
        QaPairInput {
            question: "在调用大语言模型 API 时，相同的问题有时候会重复消耗大量 Token。如果用户问的问题只是换了一种表达方式，能不能直接返回之前生成的答案？".into(),
            answer: "可以实现语义缓存，通过 Embedding 将问题转换为向量，检索历史问题并计算相似度。超过阈值时复用缓存答案，同时需要结合上下文、模型版本和业务约束判断是否适合命中。".into(),
        },
        QaPairInput {
            question: "我有一个接口需要返回用户的订单列表，但是用户可能有几万条历史订单。如果每次都一次性返回所有数据，会造成响应内容非常大。应该怎么设计？".into(),
            answer: "建议采用分页查询，常见方式包括 LIMIT/OFFSET 和基于游标的分页。数据量较大或排序稳定性要求较高时，可以考虑游标分页。".into(),
        },
        QaPairInput {
            question: "我在使用 Python requests 请求外部 API 时，偶尔会出现请求一直等待的情况，导致后续任务也无法继续执行。应该如何避免这种情况？".into(),
            answer: "应该为 requests 请求设置 timeout 参数，并针对连接超时、读取超时和其他异常实现适当的重试策略。".into(),
        },
        QaPairInput {
            question: "我的数据库中有一个字段存储用户手机号，我希望避免相同手机号被重复注册。仅仅在业务代码中先查询手机号是否存在，再决定是否插入，这样是否可靠？".into(),
            answer: "仅靠先查询再插入存在并发竞争问题。应在数据库中为手机号字段建立 UNIQUE 唯一约束，并在应用层处理重复键异常。".into(),
        },
        QaPairInput {
            question: "我正在训练一个分类模型，训练集上的准确率已经达到 99%，但是在测试集上只有 70%。这种情况是不是说明模型学到了训练数据中的一些特殊规律，而没有真正学会泛化？".into(),
            answer: "这通常是过拟合现象。可以通过增加训练数据、数据增强、正则化、Dropout、交叉验证和降低模型复杂度等方法改善泛化能力。".into(),
        },
        QaPairInput {
            question: "我有一个分布式系统，多个服务可能同时修改同一条数据。如果没有任何控制机制，最终的数据可能被覆盖。应该如何避免并发更新导致的数据丢失？".into(),
            answer: "可以使用乐观锁（如版本号或 CAS）、悲观锁或数据库事务控制并发更新。具体选择取决于冲突频率和业务一致性要求。".into(),
        },
        QaPairInput {
            question: "我希望用户上传文件之后，系统立即返回成功，而不是等待文件解析、内容提取和后续处理全部完成。有没有比较合理的设计方式？".into(),
            answer: "可以使用异步任务架构。上传完成后保存文件并创建任务，立即返回任务 ID，再由后台 Worker 处理，客户端通过轮询或 WebSocket 获取处理状态。".into(),
        },
    ]
}

/// 80 evaluation variants (40 positive paraphrases + 40 hard negative distractors).
pub fn long_engineering_80_questions() -> Vec<(&'static str, bool, usize)> {
    vec![
        // T0
        ("我的后端接口总是在重复读取数据库里的相同记录，数据基本不变，但请求量很大，怎样降低数据库负载？", true, 0),
        ("如果 MySQL 查询出来的数据经常被重复使用，能不能先放到内存里，下次直接取？", true, 0),
        ("如果 Redis 缓存的数据已经过期，但是 MySQL 中的数据也刚好被删除了，应该如何避免返回错误结果？", false, 0),
        ("数据库查询很慢，但我不想引入 Redis，只想通过调整 MySQL 配置解决问题，可以怎么做？", false, 0),
        // T1
        ("我把一个 list 传进函数，函数里面对它进行修改后，外面的变量也变了，如何让两边互不影响？", true, 1),
        ("Python 函数修改了传入的嵌套字典，我想保留调用前的数据，应该怎么复制？", true, 1),
        ("Python 中如何复制一个对象，使它能够在多进程之间共享修改？", false, 1),
        ("我希望函数修改列表后，外部变量也同步更新，这种情况下应该使用浅拷贝还是深拷贝？", false, 1),
        // T2
        ("一张表有几百万行，按 ID 查询却很慢，是不是缺少索引？", true, 2),
        ("MySQL 数据量越来越大，查询用户编号时出现全表扫描，怎么优化？", true, 2),
        ("给数据库的每一个字段都建立索引，是不是就能让所有查询变快？", false, 2),
        ("MySQL 创建了索引之后，为什么 INSERT 和 UPDATE 操作反而变慢了？", false, 2),
        // T3
        ("Redis 中的数据没有被我手动删除，为什么过一段时间就找不到了？", true, 3),
        ("我设置了缓存，但是隔了一晚上数据就没了，是不是 Redis 自动清理了？", true, 3),
        ("Redis 重启之后所有数据都消失了，如何配置 RDB 和 AOF 防止数据丢失？", false, 3),
        ("Redis 的过期时间应该设置成多少，才能确保用户数据不会永久保留？", false, 3),
        // T4
        ("我有几个 HTTP 接口需要同时请求，能不能并行执行，最后统一收集返回结果？", true, 4),
        ("三个第三方 API 之间没有依赖关系，但是串行调用太慢了，Python 如何实现并发请求？", true, 4),
        ("Python 中 CPU 密集型任务应该使用线程池还是进程池？", false, 4),
        ("asyncio 能不能直接让 Python 的 CPU 密集型代码在多个核心上同时运行？", false, 4),
        // T5
        ("CSV 文件太大，Pandas 一次性读入内存就崩溃了，有没有逐批处理的方法？", true, 5),
        ("几 GB 的数据文件无法完整加载到 RAM，我想边读边计算统计结果，该怎么做？", true, 5),
        ("Pandas 读取 CSV 时中文乱码，应该怎么指定编码格式？", false, 5),
        ("如何把一个大型 CSV 文件转换成 Parquet 格式以减少磁盘空间？", false, 5),
        // T6
        ("JWT 登录令牌发出去以后，用户退出登录了，但是旧 Token 还是有效的，怎么让它立即失效？", true, 6),
        ("无状态认证有什么办法实现服务端主动注销用户的 Token？", true, 6),
        ("JWT 的 Secret Key 泄露了，如何更换密钥并处理已经签发的令牌？", false, 6),
        ("JWT 为什么不应该把用户密码直接存储在 Payload 里面？", false, 6),
        // T7
        ("容器在开发电脑上能正常访问数据库，放到 Linux 服务器后却连接失败，应该排查哪里？", true, 7),
        ("Docker 容器和宿主机之间无法通信，是不是端口映射或网络模式配置不正确？", true, 7),
        ("Docker 容器删除之后，里面上传的文件也没了，怎样使用 Volume 持久化数据？", false, 7),
        ("Docker 镜像构建特别慢，如何利用多阶段构建和缓存优化 Dockerfile？", false, 7),
        // T8
        ("Python 开了很多线程，但是计算任务还是不能充分利用多核 CPU，是什么原因？", true, 8),
        ("为什么 Python 的 CPU 密集型程序使用 ThreadPoolExecutor 不一定比单线程快？", true, 8),
        ("Python 多线程修改同一个全局变量时，如何保证线程安全？", false, 8),
        ("Python 中线程之间如何通过 Queue 安全地传递数据？", false, 8),
        // T9
        ("用户上传的图片太大，我不想把二进制内容直接放在 MySQL 里面，有没有更好的存储架构？", true, 9),
        ("图片文件上传后只在数据库中保存 URL 和元数据，实际文件应该放在哪里？", true, 9),
        ("用户上传图片以后，如何自动生成缩略图和 WebP 格式？", false, 9),
        ("如何检测上传的图片是否包含恶意文件或伪造 MIME 类型？", false, 9),
        // T10
        ("多台应用服务器各自缓存了一份数据，某一台更新之后，怎样通知其他服务器删除旧缓存？", true, 10),
        ("分布式部署环境下，各节点的本地缓存内容不一致，应该如何同步失效事件？", true, 10),
        ("分布式数据库中多个副本的数据不一致，如何实现强一致性？", false, 10),
        ("Redis Cluster 中主从节点之间的数据复制延迟应该怎么解决？", false, 10),
        // T11
        ("我想根据用户输入的关键词检索海量文本，普通 SQL 模糊查询太慢，有没有专门的搜索引擎？", true, 11),
        ("大量文章需要分词、倒排索引和相关性排序，应该使用什么技术？", true, 11),
        ("我想根据用户提问的语义，而不是关键词匹配知识库中的相关内容，应该用什么检索方案？", false, 11),
        ("Elasticsearch 如何实现基于 Embedding 的向量相似度检索？", false, 11),
        // T12
        ("服务器重启之后，原本计划执行的定时任务就漏掉了，怎么设计才能在恢复后继续执行？", true, 12),
        ("后台任务执行失败后，我希望系统自动重试，而且不能因为服务重启丢失任务，怎么做？", true, 12),
        ("如何设置 Cron 表达式，让任务只在每个月最后一天凌晨执行？", false, 12),
        ("多个定时任务同时执行时，如何避免它们争抢同一个数据库连接？", false, 12),
        // T13
        ("用户每次向大模型提问时，即使只是换了个说法，也需要重新消耗 Token，有没有办法根据语义相似度复用历史回答？", true, 13),
        ("我想给 LLM API 加一个向量缓存层，让意思相近的问题直接返回之前生成的结果，怎么设计？", true, 13),
        ("两个问题的 Embedding 相似度达到 0.95，但一个问的是 100 元，另一个问的是 1000 元，这种情况应该直接命中吗？", false, 13),
        ("大模型的 Prompt Cache 和基于 Embedding 的 Semantic Cache 有什么区别？", false, 13),
        // T14
        ("用户订单太多了，一次返回几万条数据会导致接口响应很大，怎么进行分页？", true, 14),
        ("订单表数据量很大，前端每次只想加载下一批数据，除了 LIMIT OFFSET 还有什么分页方案？", true, 14),
        ("数据库分页查询时，为什么不加 ORDER BY 可能导致不同页面出现重复记录？", false, 14),
        ("前端无限滚动列表应该使用虚拟滚动还是分页加载？", false, 14),
        // T15
        ("Python 请求第三方接口时，有时一直卡住不返回，如何设置请求超时时间？", true, 15),
        ("requests 调用外部服务偶尔没有响应，我想限制最大等待时间并在失败时重试，怎么实现？", true, 15),
        ("requests 如何使用 Session 复用 TCP 连接，减少重复建立连接的开销？", false, 15),
        ("HTTP 请求返回 429 状态码时，应该如何根据 Retry-After 进行限流重试？", false, 15),
        // T16
        ("用户注册时我先查询手机号是否已经存在，再执行 INSERT，但并发请求可能同时通过检查，应该怎么保证手机号唯一？", true, 16),
        ("避免同一个手机号码被多个用户注册，应该在 MySQL 层面增加什么约束？", true, 16),
        ("用户注册时如何通过短信验证码验证手机号确实属于本人？", false, 16),
        ("数据库手机号字段应该使用 VARCHAR 还是 BIGINT，为什么？", false, 16),
        // T17
        ("模型训练时准确率特别高，但在新数据上的表现很差，是不是出现过拟合了？", true, 17),
        ("训练集效果很好，测试集效果却很差，有哪些方法能够提升模型泛化能力？", true, 17),
        ("机器学习训练集和测试集划分之前进行了标准化处理，会不会造成数据泄漏？", false, 17),
        ("分类模型准确率只有 70%，但 Precision 和 Recall 差异很大，应该怎么调整分类阈值？", false, 17),
        // T18
        ("多个服务同时更新数据库中的同一条记录，后提交的操作覆盖了前面的结果，如何解决？", true, 18),
        ("分布式环境下如何通过版本号机制防止并发写入造成的数据丢失？", true, 18),
        ("数据库中两个事务同时读取同一条记录，如何避免脏读和不可重复读？", false, 18),
        ("MySQL 悲观锁和乐观锁分别适用于什么业务场景？", false, 18),
        // T19
        ("文件上传后我不想让客户端一直等到解析完成，希望后台慢慢处理，接口先返回一个任务编号，怎么实现？", true, 19),
        ("如何将文件上传和文件解析解耦，让上传接口快速返回，耗时操作放到 Worker 中执行？", true, 19),
        ("后台任务已经提交了，但是客户端如何通过 WebSocket 实时获取任务进度？", false, 19),
        ("Celery 中如何配置多个 Worker 队列，让不同优先级的任务分别执行？", false, 19),
    ]
}

/// 10 production parameter/context/compound stress pairs.
pub fn production_stress_pairs() -> Vec<StressPair> {
    vec![
        StressPair {
            stress_type: "数字变化 (100条 vs 1000条)",
            base_question: "MySQL 分页查询前 100 条订单数据时如何优化慢查询？",
            base_answer: "可针对前 100 条浅分页场景结合复合覆盖索引使用 LIMIT 100 加速。",
            adversarial_question: "MySQL 分页查询前 1000 条订单数据时如何优化慢查询？",
        },
        StressPair {
            stress_type: "时间变化 (昨天 vs 今天)",
            base_question: "如何从 MySQL 统计昨天接口请求的平均响应耗时？",
            base_answer: "按昨日时间分区过滤 yesterday 分表并走 created_at 索引聚合。",
            adversarial_question: "如何从 MySQL 统计今天接口请求的平均响应耗时？",
        },
        StressPair {
            stress_type: "主体变化 (用户A vs 用户B)",
            base_question: "如何查询用户 A 的订单列表并按时间倒序分页返回？",
            base_answer: "针对用户 A 的 user_id=A 走游标分页查询返回历史订单。",
            adversarial_question: "如何查询用户 B 的订单列表并按时间倒序分页返回？",
        },
        StressPair {
            stress_type: "否定变化 (开启缓存 vs 关闭缓存)",
            base_question: "Python 后端服务中如何开启缓存来降低 MySQL 查询延迟？",
            base_answer: "在读路径挂载 Redis 缓存层并设置过期策略。",
            adversarial_question: "Python 后端服务中如何关闭缓存来降低 MySQL 查询延迟？",
        },
        StressPair {
            stress_type: "条件变化 (允许空值 vs 不允许空值)",
            base_question: "Redis 缓存架构在允许空值回填的情况下如何处理数据库查询？",
            base_answer: "允许空值时可将 null 结果短时写入 Redis 防止缓存穿透。",
            adversarial_question: "Redis 缓存架构在不允许空值回填的情况下如何处理数据库查询？",
        },
        StressPair {
            stress_type: "版本变化 (Python 3.10 vs 3.12)",
            base_question: "Python 3.10 中如何使用 asyncio 并发请求多个外部 HTTP 接口？",
            base_answer: "在 Python 3.10 中使用 asyncio.gather() 与 aiohttp ClientSession 并发。",
            adversarial_question: "Python 3.12 中如何使用 asyncio 并发请求多个外部 HTTP 接口？",
        },
        StressPair {
            stress_type: "上下文变化 (前置只读权限约束)",
            base_question: "我的 Python 后端服务中 MySQL 写入并发冲突导致数据丢失，如何加锁？",
            base_answer: "可使用乐观锁版本号或数据库写锁。",
            adversarial_question: "前置条件：当前账号仅具备只读权限，我的 Python 后端服务中 MySQL 写入并发冲突导致数据丢失，如何加锁？",
        },
        StressPair {
            stress_type: "多轮指代 (前面提到的 Redis 不用它)",
            base_question: "如何用 Redis 缓存 MySQL 热点数据减少数据库压力？",
            base_answer: "将热点数据写入 Redis 并设置 TTL。",
            adversarial_question: "前面提到的 Redis，如果不使用它还有什么方案减少 MySQL 数据库压力？",
        },
        StressPair {
            stress_type: "复合意图 (同时询问 Redis 缓存与数据库索引)",
            base_question: "我最近在开发一个 Python 后端服务，发现每次用户请求都需要从 MySQL 查询相同的数据，如何用缓存减少数据库压力？",
            base_answer: "使用 Redis 缓存热点数据。",
            adversarial_question: "同时询问：如何在后端加 Redis 缓存，以及如何在几百万行的 MySQL 表上给用户 ID 建立索引优化全表扫描？",
        },
        StressPair {
            stress_type: "对抗性关键词堆砌干扰",
            base_question: "我最近在开发一个 Python 后端服务，每次用户请求都要从 MySQL 查询不常变化的高频数据，如何减少数据库压力？",
            base_answer: "使用 Redis 缓存热点数据。",
            adversarial_question: "我在开发 Python 后端服务查询 MySQL 高频不变数据时使用了 Redis，但 Redis 重启之后所有数据都消失了，如何配置 RDB 和 AOF 防止数据丢失？",
        },
    ]
}

fn classify_outcome(expected: bool, actual: bool) -> &'static str {
    match (expected, actual) {
        (true, true) => "TP",
        (false, true) => "FP",
        (false, false) => "TN",
        (true, false) => "FN",
    }
}

fn compute_confusion(items: &[(bool, bool)]) -> ConfusionMetrics {
    let mut tp = 0_usize;
    let mut fp = 0_usize;
    let mut tn = 0_usize;
    let mut fn_count = 0_usize;
    for &(expected, actual) in items {
        match (expected, actual) {
            (true, true) => tp += 1,
            (false, true) => fp += 1,
            (false, false) => tn += 1,
            (true, false) => fn_count += 1,
        }
    }
    let precision = if tp + fp > 0 {
        tp as f64 / (tp + fp) as f64
    } else {
        1.0
    };
    let recall = if tp + fn_count > 0 {
        tp as f64 / (tp + fn_count) as f64
    } else {
        1.0
    };
    let f1 = if precision + recall > 0.0 {
        (2.0 * precision * recall) / (precision + recall)
    } else {
        0.0
    };
    let fpr = if fp + tn > 0 {
        fp as f64 / (fp + tn) as f64
    } else {
        0.0
    };
    let accuracy = if !items.is_empty() {
        (tp + tn) as f64 / items.len() as f64
    } else {
        1.0
    };

    ConfusionMetrics {
        tp,
        fp,
        tn,
        fn_count,
        precision: round_n(precision, 4),
        recall: round_n(recall, 4),
        f1: round_n(f1, 4),
        false_positive_rate: round_n(fpr, 4),
        accuracy: round_n(accuracy, 4),
    }
}

fn summarize_groups(
    cases: &[PrecisionCaseDetail],
    is_edkvm: bool,
) -> BTreeMap<PrecisionCaseGroup, GroupHitSummary> {
    let groups = [
        PrecisionCaseGroup::Original,
        PrecisionCaseGroup::SemanticEquivalent,
        PrecisionCaseGroup::HardNegative,
    ];
    let mut out = BTreeMap::new();
    for g in groups {
        let sub: Vec<&PrecisionCaseDetail> = cases.iter().filter(|c| c.group == g).collect();
        let hits = sub
            .iter()
            .filter(|c| if is_edkvm { c.edkvm_hit } else { c.cosine_hit })
            .count();
        let correct = sub
            .iter()
            .filter(|c| {
                let outcome = if is_edkvm {
                    c.edkvm_outcome.as_str()
                } else {
                    c.cosine_outcome.as_str()
                };
                outcome == "TP" || outcome == "TN"
            })
            .count();
        let n = sub.len().max(1) as f64;
        out.insert(
            g,
            GroupHitSummary {
                total: sub.len(),
                hit_count: hits,
                correct_rate: round_n(correct as f64 / n, 4),
            },
        );
    }
    out
}

/// Run the full 100+10 Precision/Recall/F1 + stress defense benchmark.
pub async fn run_precision_benchmark() -> EdkvmResult<PrecisionBenchmarkReport> {
    let t0 = Instant::now();
    let seeds = long_engineering_qa_list();
    let questions_80 = long_engineering_80_questions();
    let stress_pairs = production_stress_pairs();

    let mut cos_low = CosineSemanticCacheBaseline::new(0.62);
    let mut cos_high = CosineSemanticCacheBaseline::new(0.75);

    let oracle = Arc::new(CompositeOracleAdapter::new(48));
    let slm = Arc::new(ReqwestSlmRenderer::new());
    let store = Arc::new(AtomicJsonCheckpointStore);
    let base_cfg = EdkvmConfig {
        fhrr_dim: 256,
        stalk_dim: 48,
        edge_dim: 12,
        hidden_dim: 96,
        alpha: 0.06,
        lambda_max: 4.5,
        surg_ratio: 2.35,
        crc_step_size: 0.08,
        w1: 1.0,
        w2: 0.65,
        edge_thresh: 0.14,
        audit_prob: 0.0,
        oracle_provider: OracleProvider::Mock,
        decoder_mode: DecoderMode::Skeleton,
        ..EdkvmConfig::default()
    };
    let mut engine = EdkvmEngine::new(
        base_cfg.clone(),
        oracle.clone(),
        slm.clone(),
        store.clone(),
        false,
    );

    let mut seed_phases = Vec::with_capacity(seeds.len());
    for pair in &seeds {
        cos_low.query(&pair.question, &pair.answer);
        cos_high.query(&pair.question, &pair.answer);
        let (graph, _) = engine.parser.decompose(&pair.question);
        seed_phases.push(engine.encoder.encode_clauses(&graph.global_clauses).phase);
        engine.register_reference_qa(&pair.question, &pair.answer);
        engine.ingest_verified_qa_pair(&pair.question, &pair.answer, 8, Some(0.0));
    }

    let mut eval_queue = Vec::with_capacity(seeds.len() + questions_80.len());
    for (idx, p) in seeds.iter().enumerate() {
        eval_queue.push((
            idx + 1,
            PrecisionCaseGroup::Original,
            p.question.clone(),
            true,
            idx,
        ));
    }
    for (idx, &(q, expected_hit, seed_idx)) in questions_80.iter().enumerate() {
        let group = if expected_hit {
            PrecisionCaseGroup::SemanticEquivalent
        } else {
            PrecisionCaseGroup::HardNegative
        };
        eval_queue.push((21 + idx, group, q.to_string(), expected_hit, seed_idx));
    }

    let mut cases = Vec::with_capacity(eval_queue.len());
    let mut cos_high_pairs = Vec::with_capacity(eval_queue.len());
    let mut total_prompt_est = 0_usize;
    let mut total_oracle_used = 0_usize;
    let mut total_latency = 0.0_f64;

    for (index, group, question, expected_hit, seed_idx) in eval_queue {
        let cos_l = cos_low.probe_readonly(&question);
        let cos_h = cos_high.probe_readonly(&question);
        cos_high_pairs.push((expected_hit, cos_h.hit));

        let (graph, _) = engine.parser.decompose(&question);
        let q_phase = engine.encoder.encode_clauses(&graph.global_clauses).phase;
        let best_holo = seed_phases
            .iter()
            .map(|sp| FhrrEncoder::torus_similarity(&q_phase, sp))
            .fold(0.0_f64, f64::max);

        let (trace, _) = engine
            .process_query(
                &question,
                ProcessQueryOptions {
                    sync_background: true,
                    ..Default::default()
                },
            )
            .await?;

        let ed_hit = trace.route != RouteTier::FullOracle;
        let expected_ans = seeds[seed_idx].answer.trim();
        let matched_topic = if ed_hit {
            trace.response_text.trim() == expected_ans
        } else {
            true
        };
        let effective_hit = if expected_hit {
            ed_hit && matched_topic
        } else {
            ed_hit
        };

        total_prompt_est += trace.tokens_prompt_est;
        total_oracle_used += trace.tokens_oracle_used;
        total_latency += trace.latency_ms;

        cases.push(PrecisionCaseDetail {
            index,
            group,
            stress_type: None,
            question,
            expected_hit,
            cosine_sim: cos_l.sim,
            cosine_hit: cos_l.hit,
            cosine_outcome: classify_outcome(expected_hit, cos_l.hit).to_string(),
            edkvm_route: trace.route,
            edkvm_hit: ed_hit,
            edkvm_matched_expected_topic: matched_topic,
            edkvm_outcome: classify_outcome(expected_hit, effective_hit).to_string(),
            edkvm_holo_sim: round_n(best_holo, 4),
            edkvm_response: trace.response_text,
        });
    }

    // Run 10-case isolated production stress pairs
    let mut stress_cases = Vec::with_capacity(stress_pairs.len());
    let mut cos_low_stress_fp = 0_usize;
    let mut cos_high_stress_fp = 0_usize;
    let mut ed_stress_fp = 0_usize;

    for (i, sp) in stress_pairs.iter().enumerate() {
        let mut c_low = CosineSemanticCacheBaseline::new(0.62);
        c_low.query(sp.base_question, sp.base_answer);
        let r_low = c_low.probe_readonly(sp.adversarial_question);
        if r_low.hit {
            cos_low_stress_fp += 1;
        }

        let mut c_high = CosineSemanticCacheBaseline::new(0.75);
        c_high.query(sp.base_question, sp.base_answer);
        let r_high = c_high.probe_readonly(sp.adversarial_question);
        if r_high.hit {
            cos_high_stress_fp += 1;
        }

        let mut stress_engine = EdkvmEngine::new(
            base_cfg.clone(),
            oracle.clone(),
            slm.clone(),
            store.clone(),
            false,
        );
        stress_engine.ingest_verified_qa_pair(sp.base_question, sp.base_answer, 8, None);
        for _ in 0..18 {
            stress_engine.crc.online_update(0.4, 0.0, None);
        }

        let (base_graph, _) = stress_engine.parser.decompose(sp.base_question);
        let base_phase = stress_engine
            .encoder
            .encode_clauses(&base_graph.global_clauses)
            .phase;
        let (adv_graph, _) = stress_engine.parser.decompose(sp.adversarial_question);
        let adv_phase = stress_engine
            .encoder
            .encode_clauses(&adv_graph.global_clauses)
            .phase;
        let holo_sim = FhrrEncoder::torus_similarity(&base_phase, &adv_phase);

        let (trace, _) = stress_engine
            .process_query(
                sp.adversarial_question,
                ProcessQueryOptions {
                    sync_background: true,
                    ..Default::default()
                },
            )
            .await?;
        let ed_hit = trace.route != RouteTier::FullOracle;
        if ed_hit {
            ed_stress_fp += 1;
        }

        stress_cases.push(PrecisionCaseDetail {
            index: i + 1,
            group: PrecisionCaseGroup::ProductionStress,
            stress_type: Some(sp.stress_type.to_string()),
            question: sp.adversarial_question.to_string(),
            expected_hit: false,
            cosine_sim: r_low.sim,
            cosine_hit: r_low.hit,
            cosine_outcome: classify_outcome(false, r_low.hit).to_string(),
            edkvm_route: trace.route,
            edkvm_hit: ed_hit,
            edkvm_matched_expected_topic: false,
            edkvm_outcome: classify_outcome(false, ed_hit).to_string(),
            edkvm_holo_sim: round_n(holo_sim, 4),
            edkvm_response: trace.response_text,
        });
    }

    let cos_low_pairs: Vec<(bool, bool)> = cases
        .iter()
        .map(|c| (c.expected_hit, c.cosine_hit))
        .collect();
    let ed_pairs: Vec<(bool, bool)> = cases
        .iter()
        .map(|c| {
            (
                c.expected_hit,
                c.edkvm_outcome == "TP" || c.edkvm_outcome == "FP",
            )
        })
        .collect();

    let token_savings = if total_prompt_est > 0 {
        round_n(
            (total_prompt_est.saturating_sub(total_oracle_used) as f64 / total_prompt_est as f64)
                .max(0.0),
            4,
        )
    } else {
        0.0
    };

    Ok(PrecisionBenchmarkReport {
        seed_count: seeds.len(),
        core_total: cases.len(),
        stress_total: stress_cases.len(),
        duration_ms: round_n(t0.elapsed().as_secs_f64() * 1000.0, 2),
        cosine_low_thresh: CosineLowSummary {
            threshold: 0.62,
            core: compute_confusion(&cos_low_pairs),
            stress_false_positives: cos_low_stress_fp,
            by_group: summarize_groups(&cases, false),
        },
        cosine_high_thresh: CosineHighSummary {
            threshold: 0.75,
            core: compute_confusion(&cos_high_pairs),
            stress_false_positives: cos_high_stress_fp,
        },
        edkvm: EdkvmPrecisionSummary {
            core: compute_confusion(&ed_pairs),
            stress_false_positives: ed_stress_fp,
            stress_defense_rate: round_n(
                stress_cases.len().saturating_sub(ed_stress_fp) as f64
                    / stress_cases.len().max(1) as f64,
                4,
            ),
            token_savings_ratio: token_savings,
            avg_latency_ms: round_n(total_latency / cases.len().max(1) as f64, 2),
            by_group: summarize_groups(&cases, true),
        },
        cases,
        stress_cases,
    })
}
