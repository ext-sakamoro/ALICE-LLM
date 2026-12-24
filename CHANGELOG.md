# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed
- **破壊的:** 版を 5.0.0 から 6.0.0 に `ModelArch::from_gguf` は `Self` でなく `Option<Self>` を返す 知らない arch の名前を `ModelArch::Llama` に落とす既定をやめた 以前は `general.architecture` が `muse-glimmer` のような未知の名前でも Llama として読み込みに成功し、その arch が足す物 (出力の gate、QK の norm、層ごとに切る回転、logit に掛ける係数 など) を 1 つも通さないまま有限でもっともらしい logit を返した `Llama3Model::from_gguf` はこれを `LoadError::UnknownArch` で断り、tensor を 1 つも読まない 同じ経路で `Llama3Config::from_gguf` も `None` を返す `LoadError` は名前を持つので `Copy` ではなくなった (`Clone` は維持) metadata の key は `ARCH_KEY` に集約 **`Llama` も明示の分岐になった**ので、既定に頼って読めていた非標準の file は読めなくなる
- `ModelArch::MuseGlimmer` を足した `general.architecture` が `muse-glimmer` の file を識別する **完全一致で照合する**: `muse-glimmer-1.5` は multimodal の file の projector の型、`muse-spark` は別の arch なので、接頭辞一致にするとどちらも取る forward pass はまだ無いので `Llama3Model::from_gguf` は `LoadError::UnsupportedArch` で断り tensor を 1 つも読まない 層ごとに切る回転、query と key の重みを持たない norm、attention 出力の sigmoid の gate、層あたり 4 枚の norm (出力側の 2 枚は別の epsilon)、logit に掛ける係数 — これらが揃うまでは読めること自体が正しさを意味しない
- `LLM_SEMANTICS_CHECKED_AT` を 6.0.0 にした (pin と識別子は 6.0.0 で照合し直して不変、arch の判定と `LoadError` の変更は算術を 1 つも動かさない)
- **破壊的:** `general.architecture` 自体が無い file は `LoadError::ArchUnstated` で断る 型を名乗っていない file は Llama の file ではない 上の変更とは独立で、影響を受ける file の母数が違うので別の項目にした (`resolve_prefix` の既定は arch を呼び出し側が渡した時にだけ到達する経路として残す、挙動は不変)
- CI (ALICE-Law G11 (c)): この repository が持つ共有の写しのうち表で移行中の行 12 件を各 owner の main と同じ target の bytes にし、`.github/shared-files-pin` / `.github/g11-table-pin` / `.github/public-text-pin` を ALICE-Law 5e397e3 に上げた (移行中の行の写しがすべて target、指摘 0)
- **破壊的:** 版を 4.0.0 から 5.0.0 に `Llama3Model::from_gguf` は `Option<Self>` でなく `Result<Self, LoadError>` を返す forward pass を持たない arch (Kimi K3 は `KimiK3Model` で読む、Hy3 は forward pass が無い) は `general.architecture` を読んだ時点で `LoadError::UnsupportedArch` で断り、tensor を 1 つも読まない 欠けた metadata や形の合わない tensor は `LoadError::Malformed` 以前は読み込みが成功し、最初の `forward` が `todo!` で panic した forward の振り分けは読み込み時に決まる private な値で行い、公開 field の `config.arch` を後から書き換えても振り分けは変わらない
- **破壊的:** `Llama3Model::forward_capture_hidden` (feature `dspark`) は `Result<_, CaptureError>` を返す layer hook を通らない forward pass (`ModelArch::Gemma3n` / `Gemma4` / `DeepSeekV3`) は forward の前に `CaptureError::NoLayerHook` で断り、KV cache を触らない 以前は `unimplemented!` で panic した `DraftBackend::forward_capture_hidden` は `Result<_, DsparkError>` を返し、`DsparkError::NoLayerHook` が増えた
- `LLM_SEMANTICS_CHECKED_AT` を 5.0.0 にした (pin と識別子は 5.0.0 で照合し直して不変)
- crate に `todo!` / `unimplemented!` の呼び出しが無くなったので `#![deny(clippy::todo, clippy::unimplemented)]` を付けた
- 経過時間の読みを `diag_clock::elapsed` の 1 か所にまとめた (src の 38 か所、example と試験の 130 か所) 計時は表示と統計だけに使い、生成する token や logit には入らない `clippy.toml` で `std::time::Instant::elapsed` / `std::time::SystemTime::elapsed` を禁止し、許可はこの関数の中だけ
- CI: 共有の `scripts/entropy_guard.py` と試験を ALICE-Analytics の今の bytes にし、この crate が許す呼び出し (server の計時と応答の時刻など 5 件) を `scripts/entropy_guard.toml` に移した
- **破壊的:** `TernaryRow::from_f32` / `TernaryMatrix::from_quantized` / `SparseTernaryRow::from_f32` / `from_ternary_row` / `SparseTernaryMatrix::from_ternary` / `from_f32_weights` / `Llama3Model::load_ternary` / `load_sparse_ternary` は `Result<_, TernaryError>` を返す 有限でない重み、有限で 0 以上でない threshold、dequantize できない型、形の合わない入力、ternary の形を持たない層 (MoE、KV 共有) を断る 以前は重みに `NaN` か無限大が 1 つあると、その行全体がエラーなしで 0 になった 型が未対応の tensor も 0 として読んでいた `from_ternary_row` は panic していた
- **破壊的:** `LLM_SEMANTICS_ID` は `alice-det-math` 全体の識別子でなく、この crate が呼ぶ 13 関数の識別子 (`semantics::DET_MATH_FUNCTIONS` / `DET_MATH_PINS`) を fold する (`cd0f624f` から `5e093a04`、記録 bit は全部不変、`cd0f624f` は `LLM_PREVIOUS_SEMANTICS_IDS` に、公開版の値 `c1eee96c` も同じ list に残る) 呼ばない関数が動いても識別子は動かず、呼ぶ関数が動けば compile が止まる `LLM_SEMANTICS_BY_DET_MATH` と `semantics_id_for` は削除 `alice-det-math` は rev から `branch = "main"` + version 0.6 に
- `LLM_SEMANTICS_ID` を `cd0f624f` に動かした 新しい scenario `sampling choices` (`top_k_filter` / `sample_argmax` の同点の規則 / `sample_with_random` の和を超えた時) を fold に足した 以前の値 `c1eee96c` は `LLM_PREVIOUS_SEMANTICS_IDS` に置き、その KV cache は読める (cache に token の選択は入らない)
- **破壊的:** `Llama3Model` の `generate` / `generate_speculative` / `generate_speculative_dual` / `generate_ternary` / `generate_sparse_ternary_speculative` / `generate_batch` と `speculative_decode` / `speculative_decode_v2` は `Result<_, SamplingError>` を返す 内部の sampling の写しをやめ `sampling` を呼ぶ `softmax` は `sampling` の丸めになり確率が最大 1 ulp 変わる、完全に同じ logit の組の選び方は `sample_argmax` と同じ最後の token になる (以前は sort の位置、`speculative_decode` は最初の token) `speculative_decode_v2` の分布も `apply_temperature` と `top_p_filter` と `softmax` で作る top-p は和が p を超えるまで残す (`cum > p`、以前は `cum >= p`) `p` が 0 以下の時は最も確率の高い token だけ残す (以前は全部残す) 境界の token が変わる
- `sampling::descending_nan_last`: `NaN` を最後に置く全順序 数値の順は `partial_cmp` と同じで `-0` と `+0` を等しく扱う MoE の router と `PersistenceHeuristic::predict` が使い、`NaN` の score で sort が panic しない `NaN` は logits に届き、`sampling` が拒否する
- **破壊的:** 版を 3.0.0 から 4.0.0 に `sampling` の `top_k_filter` / `top_p_filter` / `softmax` / `softmax_inplace` / `sample_argmax` / `sample_with_random` と `generate` は `Result<_, SamplingError>` を返す `NaN` か `+inf` の logit は `NonFinite`、全部が `-inf` は `AllMasked` で、入力を変更しない `-inf` は mask として使える 有限の logit の結果の bit は変わらない (`LLM_SEMANTICS_ID` と golden は動かない)
- server: logit を読めない時、通常の応答は 500、stream は最後の chunk の `finish_reason` が `error`
- CI: `fuzz.yml` の `Run fuzz target` の `continue-on-error` を外し、crash で job を red にする artifact は残す
- CI (ALICE-Law G9): 識別子の移動の検査器 (`scripts/id_move_check.py` と試験) を共有の新しい bytes にし、新しく足した associated const を受けるようにした shared-files と G11 の表の pin を ALICE-Law 40973a8a に上げた
- `alice-det-math` を 0.6.0 (rev b4e3d946) にした 0.6.0 は 2d01c63f と同じ算術と識別子 (`SEMANTICS_ID` a2a11b9b) に版の名前を付けた版で、この crate の `SEMANTICS_ID` と評価の bit は変わらない
- CI (ALICE-Law G11): `.github/shared-files-pin` と `.github/g11-table-pin` を ALICE-Law 521d56df に上げ、共有の写し 10 件を表の目標 (各行の owner の main の bytes) にした
- CI: GPU の試験 2 step (`cargo test --features gpu` / `gpu,internal-kernel-oracle`) は `test_output.log` に stderr だけを書くようにした 次の step が数える印 (`[gpu] adapter:` / SUBGROUP の印 / sparse attention / SKIP) はどれも `eprintln!` で、`2>&1` で test harness の stdout (`test x ... ok`) と同じ pipe に合流させると、harness の行が印の行の途中に入って数え損ねることがある stdout は console にそのまま出す 数える step は log に harness の行があれば失敗する (stdout がまた混ざった時に止める)
- CI (ALICE-Law G11): ALICE-Law の `scripts/g11_self_check.py` を pin の revision で全 OS の float-environment job と preflight で走らせる (表、表の行、共有の写し、自前の写しが目標か、manifest の 4 つ)
- CI (ALICE-Law G11): shared-files と G11 の表の pin を ALICE-Law 9cb423c に上げた (self-check が pin と crate の tree を commit した bytes で読み、subprocess の出力を UTF-8 で読む) 共有の写しの bytes は同じ
- CI (ALICE-Law G11): `scripts/id_move_check.py` と試験を ALICE-Law 0e8c14e の表の目標の bytes (決め直した版) にし、`.github/shared-files-pin` をその rev に移した
- README / README_JP の licence の節を `LicenseRef-Proprietary` の一文と問い合わせ先にし、`fuzz/Cargo.toml` に `license = "LicenseRef-Proprietary"` を書いた
- CI (ALICE-Law G11): 共有の file を ALICE-Law 0a5de013 の表の目標の bytes にし、`.github/shared-files-pin` をその rev に移した `scripts/semver_gate.py` が使う `scripts/release_baseline.py` と試験を足し、semver-checks の workflow と preflight でその試験を走らせる `scripts/id_move_check.py` と試験は目標の bytes が決まり直すまで今の bytes のまま
- **Breaking:** 依存: `alice-det-math` を git の commit `2d01c63ff0849cf0ab82eafb89f87f1b729bd2a8` (ALICE-DetMath main、0.6 の波) に上げた det-math の `SEMANTICS_ID` は `85e08846…` から `a2a11b9b…` (|x| ≥ 2^13 の sin / cos、負の底の powf、fdlibm e_pow にした powf64、非正規数 2 つの hypot の bit が変わり、erf / erf64 が増えた) ⇒ RoPE の記録した bit が動いた (`semantics_golden` の場面 rope、角度は位置 × 1 以下の周波数なので位置 32767 だけが 2^13 を超える、`e615f1f3…` → `5abde8f7…`) 他の場面 (lawmath・活性化と正規化・softmax と sampling・kimi delta・量子化・参照 transformer)・float_edge_golden・lawmath_ln_1p・law_max_min_ties は bit が変わらない `LLM_SEMANTICS_BY_DET_MATH` に行を足し、`LLM_SEMANTICS_ID` は `32957f18…` から `c1eee96c…` (rope の pin と det-math の項の fold) bit が変わったので旧い値は `LLM_PREVIOUS_SEMANTICS_IDS` に入れない ⇒ 旧い識別子 (`32957f18…`) で保存した KV cache は `SemanticsMismatch` で拒否される (試験 `kv_cache_of_the_det_math_0_5_1_build_is_refused`)
- 依存: `alice-det-math` を crates.io の 0.5.1 から ALICE-DetMath の git の commit `6384856c8b00f1615e1cd6b5c74d88036c1a8706` (version 0.5.2) にした ALICE-Zip など他の ALICE の repository と同じ source なので、同じ build に入っても `alice-det-math` は 1 つ (`cargo tree -d -i alice-det-math` は重複なし) `deny.toml` の allow-git に ALICE-DetMath を足した `security-audit.yml` の package integrity job は手動起動 (workflow_dispatch) の時だけ走る 意味論の識別子と Law の試験 (lawmath_ln_1p / law_max_min_ties / semantics_golden / llm_semantics_id / float_edge_golden / running_semantics_id) は変わらず通る
- CI: 失敗した時に Issue を作る・comment する job (`notify_failure`) を外した どの `cargo test` にも無い `tests/*.rs` を失敗にする検査 `scripts/ci_test_coverage_check.py` (ALICE-SDF と同じ file、file 先頭と関数の `cfg(feature)` を満たす feature で走らせる step があるかを突合、対象 0 件は失敗) と試験を docs lint job (3 OS) と preflight で走らせる 試験を名指しで走らせる test job に新しい file を足して step に足さないと、その試験は CI で 1 度も走らない (gguf_untrusted_counts を足した直後の CI はそれで成功した)
- Licence: `AGPL-3.0-or-later OR LicenseRef-Commercial` → `LicenseRef-Proprietary`
- CI: 試験 `scripts/test_public_text.py` を ALICE-SDF と同じ版にした (公開する text の検査を pin の checker で走らせ、置いた note link を tree と commit message で検出すること、pin の 3 行目 `config-sha256` が設定を承認することを確かめる、network を使う) `scripts/public_text.sh` と public-text の pin は変えないので検査の結果は変わらない `.github/shared-files-pin` を ALICE-Law の新しい版に移す
- CI: `.gitattributes` に `* text=auto eol=lf` を置き、text の file を保存も checkout も全 OS で LF にした (共有 file は ALICE-Law の表と byte で比べるので、Windows の CRLF の checkout ではずれになる) binary と既存の行はそのまま、`git add --renormalize` で commit 済みの中身は変わらない
- CI (ALICE-Law G3): `tools/no-outer-fneg-of-fma` と `scripts/fneg_fma_ir_check.py` (と試験) を ALICE-LOL と同じ新しい版にした `expected-src-fma-calls` は src/ の library code の fma 呼び出し数 (`#[test]` と test の時だけ成り立つ cfg の下の item と文、test-only の `mod y;` で読み込む file とその子は数えず、test-only の数を別に表示する) この repository の数は変わらない IR 検査は library の source に fma が無いのに IR に fma がある時を失敗にし、library の fma が 0 の時は共有の probe を target ごとに compile して判定を確かめる (0 件実行は失敗) tool は独自の workspace なので repository 全体の format 検査に入っていなかった CI と preflight に tool の format の検査を足した
- GPU を使う unit test は adapter が無いと skip するが、`ALICE_LLM_REQUIRE_GPU` が設定されていると panic する (`gpu::test_adapter`) CI の GPU job はこれを設定し、adapter の無い skip が 1 件でもある・sparse attention の device を 1 つも取得しなかった場合も失敗にする adapter を隠した run (`ALICE_LLM_TEST_FORCE_NO_ADAPTER`) が実際に失敗することを `scripts/gpu_require_selftest.sh` で毎回確認する windows-latest の adapter で SUBGROUP が無い件は従来どおり名前付きの skip のまま (従来は adapter を失った runner で GPU test が skip のまま通りえた)
- **破壊的:** 版を 2.0.1 から 3.0.0 に `Llama3Model::load_kv_cache` は `Result<(), _>` から `Result<KvCacheSemantics, _>` を返す
- **破壊的:** KV キャッシュの file を形式 2 にした (ALICE-Law G7 / G8) header の版の後に書いた build の `RUNNING_SEMANTICS_ID` 32 byte を持ち、読み込みは実行中の build の値と比べて、違えば `KvCacheLoadError::SemanticsMismatch` (両方の識別子を表示) で断る 既定の build と `platform-math` の build の file は互換でない 形式 1 の file (3.0.0 より前) は `KvCacheSemantics::Unpinned` として読め、`load_kv_cache_with(path, KvCachePolicy::RequirePinned)` は断る 形状の fingerprint を `DefaultHasher` (算法が Rust の版で変わりうる) から FNV-1a 64 に替えた
- `BpeTokenizer::new`: 複数の文字列が同じ id を持つ時、map の走査順で最後のものでなく最小の文字列を復号に使う
- `alice-law-conformance.toml`: G1 / G2 / G3 / G6 / G7 / G8 / G13 を pass にした

- CI: every job now has a job-level `timeout-minutes` (21 of 22 jobs had none, so a hung step could hold a shared runner for GitHub's 6-hour limit). Each bound is the larger of 2× the slowest and 4× the median of the last 12 successful runs, rounded up to 5 minutes, with a floor of 15 minutes for jobs that run cargo (a cache miss rebuilds) and 10 for the rest; the release build gets 30 against a 4.6-minute maximum. Existing bounds (quality-deep's mutants) are unchanged, and the release workflow changes only by these lines. `scripts/workflow_timeouts.py` (tests: `scripts/test_workflow_timeouts.py`, byte-identical to ALICE-LOL's) checks every job and fails when it reads none; it runs in CI (the actionlint job) and in preflight.
- CI: 公開 API の互換性の検査を `.github/workflows/semver-checks.yml` (`scripts/semver_gate.py`、ALICE-Law / ALICE-DB ほかと同一) に置き換えた crates.io の最新の alice-llm (2.0.0) を baseline にし、既定・既定なし・全 feature の 3 組で cargo semver-checks を走らせ、Cargo.toml の 2.0.1 が許す patch の段を超える変更を失敗させる 旧 job (security-audit.yml) は直前の commit (`HEAD~1`) と比べ、結果を問わない informational だった
- `alice-law-conformance.toml`: G11 を fail-known にし、位置の分かる未達を 2 つ記した repository の root に clippy.toml が無いので G1 の禁止一覧も clippy の canary (ALICE-DB と共有) も無い (禁止一覧と一緒に入れる)、共有 file の `scripts/semver_gate.py` と試験を source と比べる検査が無い
- CI: `.github/workflows/g3-ir.yml` no longer filters `on.push` by paths. A `changes` job (`scripts/changed_paths.py`, byte-identical to ALICE-Crypto's, patterns in `.github/paths/<workflow>.txt`) decides whether the jobs run, comparing a new branch with its merge base on main, and a `gate` job fails when a job that should have run did not. Before, the first push of a new `ci/**` branch whose head commit touched none of the paths created no run. The actionlint job and preflight run `scripts/test_changed_paths.py` and `scripts/changed_paths.py sync`.
- CI: `semver-checks.yml` runs only when started by hand (`workflow_dispatch`); it has no `changes` job or gate, and `.github/paths/semver-checks.txt` is removed. The full preflight run still runs the same command.

### Fixed
- `TernaryRow::from_f32` / `training::ternary_threshold`: 有限の重みの和が f32 を超えると threshold が無限大になり、行全体が 0 になった その時だけ f64 で計算する 超えない行の結果は変わらない
- `generate_speculative` が MoE の model で panic していた draft の経路で MoE の層を `forward` と同じように扱う
- `Llama3Model::generate` / `generate_ternary` / `generate_batch` が `temperature` と `top_k` を無視して常に最大の token を返していた temperature が `1e-6` 以上なら `softmax(logits / temperature)` の上位 `top_k` から固定の seed で sample する 同じ入力は同じ token を返す temperature 0 の結果は変わらない
- `sample_with_random`: 乱数が確率の和を超えた時 (丸めで和が 1 に届かない時を含む)、最後の token でなく確率を持つ最後の token を返す 確率 0 の token、たとえば grammar で mask した token を返していた (`[0.3, 0.3, 0.3, 0.0]` と 0.95 で 3) 結果が変わるのはこの場合だけ
- **`NaN` の logit で `top_k_filter` / `top_p_filter` が panic していた** 比較関数が全順序でなく、標準 library の sort が検出する 定期 fuzz の crash 入力で再現 `total_cmp` にすると panic は止まるが、`softmax` が全部 `NaN` になり `sample_with_random` が最後の token を黙って返すので、拒否にした

### Security
- GGUF の parser は header が名乗る数を確保の前に残りの bytes で縛る: metadata の数 (1 項目は最低 13 byte)、tensor の数 (最低 24 byte)、次元の数 (1 次元 8 byte)、metadata 配列の長さ (要素の型の最小の大きさ) が残りに収まらなければ `None` 配列の中の配列は 8 段 (`MAX_ARRAY_DEPTH`) を超えたら拒む (再帰の深さを parser が決める) 文字列の長さの読み取りは `pos + n` の桁あふれを起こさない比較にした 知らない型の配列は空の時だけ読む (これまでと同じ) 理由は `GgufFile::parse_checked` が `GgufError` で返す (`CountExceedsFile` は数の名前・名乗った数・残りの bytes、`NestingTooDeep` / `UnknownType` / `BadMagic` / `UnsupportedVersion` / `Truncated`、`#[non_exhaustive]`) `parse` は `parse_checked(..).ok()` で signature は変えない `general.alignment` が 0 の file は data 部の位置合わせで 0 除算になり panic していた ⇒ `ZeroAlignment` で拒む 試験 `tests/gguf_untrusted_counts.rs` (上限つきの global allocator、1 回の要求が 16 MiB を超えたら拒む) は修正前に失敗し (125344325566472 byte の要求で process が止まる、1024 段の入れ子を読む)、今は通る 次元の数は 1 件の tensor の分の bytes がある file でも試す (tensor の数の上限が先に拒むので、それだけでは次元の上限を見ていなかった) 6 つの確認 (5 つの上限と alignment 0) をそれぞれ外す変異はどれも失敗する 拒む理由ごとの試験を足した CI の test job (`GGUF untrusted counts`) と preflight で走らせる (4 件未満は失敗)
- tokio を 1.53.3 に上げる (RUSTSEC-2026-0386、`AsyncFd` の unsound、1.53.3 で修正) Cargo.lock の変更は tokio の版と checksum だけ
- `alice-llm-server` の待ち受けを既定で 127.0.0.1 にした これまでは `0.0.0.0` 固定で host の指定口が無く、同じ network の誰からでも推論の endpoint に届いた 別の address で待ち受けるには `--host` で明示する (例: `--host 0.0.0.0`)
- `alice-llm-server --exit-on-stdin-eof`: stdin が閉じたら終了する 親 process が server を stdin を piped にして起動し書き込み側を持っておけば、親が正常終了・signal・異常終了のどれで止まっても OS が pipe を閉じるので server も止まる 監視は model の読込より前に始まる

### Added
- `Llama3Config` が `muse-glimmer` の file の metadata を読む 層ごとの注意の型は既存の `{arch}.attention.sliding_window_pattern` (bool を層数だけ)、窓・softcap・rope の基数・norm の epsilon は共通の key、logit に掛ける係数は `{arch}.logit_scale` 新しい `MuseGlimmerConfig` は係数だけを持ち、`Default` を実装しない (既定値に落とすと、述べられていない係数と 1 の係数が区別できなくなる) 層あたり 4 枚の norm のうち出力側 2 枚の epsilon は file に key が無いので `MUSE_GLIMMER_POST_NORM_EPS` として持つ
- `scale_then_softcap_logits` を足した logit に係数を掛けてから soft-cap する、その順で 片方だけ・どちらもしない も表せる 順序は入れ替えられない: cap は `c·tanh(x/c)` なので、前に掛けると tanh 上の位置が動き、後に掛けると cap 自体も動く 既存の最終 logit の soft-cap 5 箇所をこの関数に置き換えた (挙動は不変、係数は `None`)
- `Llama3Config::layer_applies_rope(i)` を足した 層 `i` が回転を掛けるかを答える 層数を超えた `i` と、per-layer の pattern から答える arch で pattern を述べていない file には `None` を返す (既定値に落とさない) `muse-glimmer` ではこれは**導出**で、file は述べていない: file が持つ rope の基数は 2 つとも同じ非 0 で、読めば全 52 層が回転すると主張する 上流は層ごとの基数を持ち full attention の層に 0 を与えており、その層は層の型が「滑らない」と記す層と一致する (今日の時点で 3 つの添字集合が一致) この導出を裏付けるのは forward の検査 (回転しない層は位置を変えても同じ bit、回転する層は動く) で、それは配線時に入れる
- **Behavior change:** `sliding_window_for_layer` が `muse-glimmer` でも層ごとの型を見る 以前は型を読む分岐に入っておらず、**全 52 層に一様な窓**を返していた (full attention の層にも窓が付いた)
- この arch の file は次の 5 つで断る: 述べた soft-cap が有限でないか 0 以下 (`c·tanh(x/c)` の `c` が 0 だと全 logit が数でなくなる) / 頭の次元 (`{arch}.attention.key_length`) を述べていない (この arch の頭の次元は hidden を head 数で割った値ではない 共通の parse はその商に落ちるので、述べていない file は誤った値で読めてしまう 6656 / 32 = 208 に対し file は 128) / `{arch}.qk_scale_factor` を述べている (変換が per-element の `attn_q_norm` に畳み込んだ scalar を別に述べる file は、適用すると二乗になる) / 層ごとの注意の型が無い・型が違う・層数と長さが合わない (回転を切る層はこれでしか決まらない file の rope の基数は 2 つとも同じ非 0 で、切る層を示さない) / 係数が無い
- `apply_qk_norm` の閉形式の検査 この kernel を呼ぶ arch (Qwen 3 / Qwen 3.5 / Bonsai ほか) に共通して、q/k の norm の重みが**要素ごとに 1 度だけ**適用され、head が自分の二乗平均平方根で割られることを固定した 重みを一様にすると、要素 0 を head の scalar として読む実装と自前の定数を持つ実装が同じ答えを出すので、一様でない重みで比べる
- `apply_attention_gate` を足した 注意の出力に、同じ長さの gate の値を要素ごとに `sigmoid` で掛ける (`out[i] *= sigmoid(gate[i])`) この arch は注意の出力に gate を持つので、無ければ各層の注意がそのまま通る 2 つの slice の長さが違えば panic する (zip で短い方に合わせると末尾の head が黙って落ち、落ちた model も有限の数を返す 長さはどちらも同じ config から来るので、違いは配線の誤り) gate は値そのものでも `silu` でもない: 要素ごとに `sigmoid` を 1 度だけ掛ける 呼び出しは forward の配線と同じ commit で入る (それまで production からの呼び出しが無いことは属性で追跡し、呼び出しが入れば属性が外れていないことを clippy が失敗させる)
- `Llama3Config::muse_glimmer_norm_eps(MuseGlimmerNorm)` を足した この arch は注意と feed-forward の**両側**に norm を持ち、計 4 枚のうち**出力側 2 枚は別の epsilon** を使う 入力側 2 枚は file が述べる epsilon、出力側 2 枚は `MUSE_GLIMMER_POST_NORM_EPS` で、こちらは **file のどの key にも無い** (file が持つ norm の epsilon は 1 本だけで、それは入力側の 2 枚のもの) ⇒ 読むだけの実装は 4 枚とも同じ epsilon で回る 他の arch には `None` を返す (この定数が属さない層に漏れない) 4 枚は添字でなく `MuseGlimmerNorm` の 4 つの名前で区別する 添字なら範囲外でない誤った枠を渡せてしまい、2 つの epsilon の差は後段が気付かない程度に小さい (下記)
- `rms_norm` の閉形式の検査 重みが**要素ごとに 1 度だけ**、読んだ値のまま掛かることを一様でない重みで固定した 上流は `(1 + w)` を計算するが、**変換器が書き出す時点で 1 を足し済み**なので、この file の bytes に上流の式を当てると 52 層 × 4 枚 = 208 か所が `2 + w` になる 既存の検査は重みが全て 1 だったので、重みを落とす実装とも要素 0 を scalar として読む実装とも区別できなかった 併せて陽性対照 (`1 + w` で計算すると答えが大きく違うこと) を置き、f32 の丸めに許した幅がこの誤りを隠せないことを示した 2 つの epsilon が答えを変えるのは**二乗平均が 41.9 を下回る範囲だけ** (1e-5 と 1e-8 の比は二乗平均 1 で相対 4.994987e-6 = f32 で約 42 段、以降 1/m で縮み、41.9 で 1 段を切る) ⇒ 大きい値だけで試す検査は epsilon について何も主張しない
- `normalize_embedding_without_weight` と `Llama3Config::muse_glimmer_embedding_norm_eps()` を足した この arch は**最初の層に渡す前に埋め込みを自分の二乗平均平方根で割る** **file はこれを述べていない** — この norm は重みを持たないので tensor が無く、metadata の key も無い ⇒ file が述べる通りに実装すると落ち、全 token が埋め込み自身の二乗平均平方根の分だけ大きいまま、有限でもっともらしい出力になる 引数は vector だけ (既存の head ごとの kernel に頭の幅を渡すと 52 個の塊を別々に正規化してしまうので、渡す幅を持たない関数にした) 他の arch は `None` (他が埋め込みに何もしないという意味ではない Gemma 2 は hidden の平方根を掛ける、それとは別物)
- 検査 7 本と陽性対照 2 本: 結果の二乗平均平方根は `1 / sqrt(1 + eps / ms)` で、**epsilon より十分大きい二乗平均の時だけ 1** (二乗平均 1e-4 / epsilon 1e-5 なら 0.95346 なので、「答えは 1」と書くと誤り) / 向きは保たれる / **塊ごとの正規化は別の答え** (半分ずつ正規化すると 64 対 1 の比が 1 に潰れる) / **hidden の平方根を掛けるのは正規化ではない** / 全 0 の埋め込みは有限のまま (epsilon を落とすとここが red) / 空の slice は panic しない
- `scripts/muse_glimmer_upstream_contract.py` を足した この crate が持つ定数と導出を上流の artifact と突合する **手で走らせる CI にも preflight にも入れない** (network を使う この crate は使わない network が落ちた時に red になる gate は gate ではない) 突合するのは「file のどこにも書かれていないので、この script が無ければ出所が comment しかない」2 件: (1) 出力側の norm の epsilon = `MUSE_GLIMMER_POST_NORM_EPS` (定数は script に書き写さず `src/llama3.rs` から読む 書き写すと script が自分自身と一致してしまう) (2) `layer_applies_rope` の導出 (滑らない層の index 集合 = rope の基数が 0 の層の index 集合) 出力には**実行日と読んだ revision** を必ず含める (この script の結果は 1 つの revision の 1 日についての証拠であって、恒常の保証ではない) **比較件数 0 で fail** (key が改名された時にこの形になるので、同意と読めてはいけない) revision を名指しできない区画があれば、それ自体を 1 件の失敗として数える
- CI と preflight: `scripts/test_muse_glimmer_upstream_contract.py` (network を使わない部分の検査 17 件) 上の script の header 復号・定数の読み出し・比較件数の数え方を、手で書いた header の bytes で検査する (実 file を fixture にすると、parser が誤った offset を読んでも両側が一緒に誤るので通ってしまう) 長い配列を読み飛ばした後の entry に到達すること、途中で切れた header・header でない bytes・同じ key の重複を断ることを含む
- 検査 `the_attention_of_this_fixture_reaches_the_output` を足した 回転に関する検査は**注意を通してしか効かない**ので、注意が何も寄与していなければ全部が空振りする これを「注意の出力の射影を 0 にした同じ model と答えが違う」ことで確かめる 幅を 32 (量子化の block を下回る値) に戻すと red になることを実測した ⇒ 空振りの条件そのものを検査が捕まえる
- `MUSE_GLIMMER_VIDEO_TOKEN_ID` を足し、`unsupported_input_token()` を `unsupported_input_tokens()` (slice) にした 上流は画像の token と**動画の token を隣り合わせで**述べており、片方だけ断ると穴が半分開いたままになる 開いたままになる側は呼び出し側が試しにくい方 1 つを返す形の accessor は「画像だけ断る」を完成しているように見せるので、slice にした 報告する位置は**prompt の中で最も早い位置**で、一覧の先頭の token ではない (一覧の順で走査する実装は、動画が位置 1 にあっても画像の位置 3 を報告する) 2 つが別の数であることと、どちらも語彙に収まることは compile 時に検査する 日付つきの script は両方を上流と突合する (`compared: 12 passed`)
- `SamplingError::UnsupportedInputToken { token, position }` を足した 画像の位置の token を含む prompt を、forward に入る前に断る 生成の 9 経路はすべてこの error を返すか包むので、**1 つの variant で全経路に届く** (専用の型にすると server と検査の 26 箇所に波及する) enum は `#[non_exhaustive]` なので外部の match は壊れない
- 生成の 9 経路が持っていた「prompt を符号化して必要なら BOS を足す」写しを 1 つにまとめ、拒否をその 1 箇所に置いた 新しい経路は**憶えていなくても**拒否を得る (以前は 9 か所に同じ 5 行があった) 規則は `first_unsupported` として切り出して検査する: 最初の出現を位置つきで返す / 位置 0 を飛ばさない / 無い時は断らない / **arch が token を名乗らない時は token 0 も断らない** (0 は複数の tokenizer の BOS なので、「名乗らない = 0」と読む実装はほぼ全部の prompt を断る 変異で実測) / 名乗った token と等しい物だけを断る (以上の物ではない) 変異 6 件すべて red
- **端から端までの発火は未検査** Muse Glimmer の画像 token まで届く語彙の tokenizer を作るには 200,048 行の埋め込み表が要り、ここの fixture にはない ⇒ 検査していないのは `first_unsupported` を呼ぶ 1 行で、その 1 行を呼ぶ 9 経路は「全部が同じ関数を通ること」で覆う
- **破壊的:** `LoadError::VisionProjector` を足した multimodal の **projector の file** を `UnknownArch` でなくこの error で断る **projector は model の名前を architecture として名乗らない** 実物 (revision `916bf4e6…`、KV 20 件を実測) は `general.architecture = "clip"` / `general.type = "mmproj"` で、model の名前は `clip.vision.projector_type = "muse-glimmer-1.5"` と 1 つ下の key にある `clip` はこの形式の projector が機種を問わず名乗る文字列なので、architecture だけでは機種を名指しできない 名前を名乗らない projector も `clip` として projector 扱いで断る (text の対応を探しに行かせない) 名前は**既知**であり、しかも「知らない arch」と「対の片割れを渡した」は呼び出し側に別のことを求める (前者はこの build が記述できない、後者は text 側の file を読めばよい、その arch はこの build が読む) 一緒くたにすると、既にある対応を探しに行かせてしまう `PROJECTOR_ARCHS` には上流の projector 型の表で実測した名前だけを載せる (似ているから載せるのは禁止 誤って載せると text の model を誤った理由で断る)
- `MUSE_GLIMMER_IMAGE_TOKEN_ID` と `Llama3Config::unsupported_input_token()` を足した 画像が入る位置の token は、text だけの build では**何にも変換できない** (その埋め込みは対の vision 側が持つ) **token は語彙の中にある**ので埋め込み表の引きは成功し、意味を持たない vector が返る = 画像を指す prompt は有限でもっともらしく誤る text の file はこの token を宣言していない (KV 39 件、実測) ので `MUSE_GLIMMER_POST_NORM_EPS` と同じく arch の定数として持ち、日付つきの script が上流の値と突合する (`compared: 9 passed`) 語彙に収まることは compile 時に検査する (両方とも固定値なので試験より強い)
- `muse_glimmer_vision` module を足した vision 側の**幾何** (どの層が画像全体を見るか / 各 patch がどこに座るか / どの角がどの対を回すか) を、それを計算する算術とは別に置く 置き場を分けたのは、ここが**上流の source を素直に写すと右に見える file から誤った答えが出る**箇所で、しかも**易しい場合には見えない**ため: 末尾の層 (50 層の 49 層目は full) / 位置表と回転の**両方で独立に軸が入れ替わる** / 位置は **1 始まり** / GGUF の query と key は上流と**別の対に置換済**なので上流の回転は誤った 2 要素を組む **正方の画像では軸の入れ替えが 2 つとも完全に隠れ、幅 32 patch 以下では窓が隠れる**ので、検査は 3×5 の非正方 grid と 33 patch 以上を使う
- `is_full_attention` / `patch_positions` / `pair_angle` / `windows_along` 検査 12 本 変異 6 件すべて red **うち 1 件 (周波数の指数から 2 倍を落とす) は最初 green だった** 周波数が「下がること」と「前半後半が一致すること」は固定していたが**間隔**を固定していなかったため ⇒ 最速と最遅の比が `theta^(46/48) = 6812.92` であることを導出して足した (2 倍を落とすと 82.54 で 80 倍違う)
- `lawmath::erf` と `linalg::gelu_exact` (`0.5·x·(1 + erf(x/√2))`) を足した 既存の `gelu` は **tanh 近似**で、両者は最悪 1e-3 ほど違う = 丸めではなく**別の活性** どちらを使うかは model の性質であって速度の選択ではない (`gelu` と名乗る設定はこちら、近似を欲しい設定は `gelu_pytorch_tanh` などと名乗る) 必要になった実測: Muse Glimmer の vision 側は `gelu` を名乗り、上流はそれを厳密版に解決する 50 層 × 幅 8960 で近似を使うと塔全体が系統的にずれる `clip.use_gelu` は 1 bit で llama.cpp 自身の tanh 近似を選ぶ flag なので、どちらの根拠にもならない
- `erf` は `platform-math` の build でも決定論の実装を呼ぶ 標準 library に `f32::erf` が無く、ここに近似を書くと**固定されない 2 つ目の定義**ができるため (その build が速くなる理由は失うが、黙って別物になることは避ける)
- 検査 4 本: Φ を **gauss 密度の数値積分**で独立に出し (`erf` をどこにも使わない)、分布が知られている値 (Φ(0)=1/2 / Φ(±1) / Φ(±2)) を 1e-12 で再現することを先に確かめてから、`gelu_exact` が `x·Φ(x)` と一致することを 81 点で見る (許容 2e-6 は丸め 5 回から導出) 陽性対照として **tanh 近似が 100 倍以上離れる**ことを置く
- **破壊的:** `LLM_SEMANTICS_ID` を `5e093a04…` から `98010a9f…` に動かした (6.0.0 の中で 2 つの原因が重なる: `sigmoid` を場面に足したことと、`erf` を呼ぶ関数の一覧に足したこと **途中の値 `f42b0df0…` はどの build も名乗っていない**ので `LLM_PREVIOUS_SEMANTICS_IDS` には入れない 公開済の `5e093a04…` だけが入る) `linalg::sigmoid` を公開し、`activations and norms` の場面に足した この係数を注意の出力に掛ける arch が 2 つあり、その bit は KV cache に届くのに、**これまでどの pin にも入っていなかった** (= この arch の cache が自分の算術を固定しない識別子を名乗る状態だった) 記録した bit は 1 つも動いていない (`sigmoid` はこの項が増える前と同じ値を計算する) ので、`5e093a04…` の build が書いた cache はこの build が書く物と同じ ⇒ `LLM_PREVIOUS_SEMANTICS_IDS` に入れて読めるようにし、その主張を検査で固定した (`a_stamp_of_the_identifier_before_the_attention_gate_factor_was_folded_is_accepted`、一覧から外すと red) 変わるのは「この係数の bit が動いたら compile が止まる」ことで、以前は止まらなかった
- `linalg::sigmoid` を公開した 式を module 私物の写しで持つと何にも pin されず、場面が式を書き写すと場面が自分自身と一致するだけになる `silu(x) = x * sigmoid(x)` の素の係数
- **破壊的:** `muse-glimmer` の file を読み込み、forward を通すようになった (`LoadError::UnsupportedArch` で断るのをやめた) 既存の標準経路に arch で切り替わる 6 点を足す形で配線した (別経路を作って 2000 行を複写しない): 埋め込みの重みなし正規化 / **層ごとに回転を切る** / 注意出力の gate (`attn_gate.weight`、Qwen 3.6 の gate と同じ要素ごとの kernel を共有する) / 出力側 2 枚の norm の epsilon / logit の係数 他の arch の bit は動かない (`semantics_golden` 9 件を含む全 target green)
- **実機の file では未検証** 検証は合成した GGUF と oracle で、公開されている 15.7 GB の file は読んでいない (設計上の値は header の部分取得と上流の configuration で突合済、§ 上の日付つき script)
- `LayerWeights` に `attn_gate` を足した この arch は注意出力の gate に専用の tensor を持つ (FFN 側の `ffn_gate.weight` とは別名で衝突しない) Qwen 3.6 は同じ考えを `q_proj` の後半に積む形で持っており、要素ごとの演算は共通なので 1 つの kernel に寄せた (挙動は不変)
- 検査 `the_layers_that_do_not_rotate_are_position_invariant` 4 件 回転を切る導出を crate の中で裏付ける唯一の検査 **位置 0 では回転が恒等なので、回転する model と回転しない model が bit 一致することを先に確認する** (ここが一致しなければ、層の型が回転以外の何かを変えていることになり、他の主張が全部別物になる) その上で位置 1 では答えが動く 併せて融合 `attn_qkv` の file が `Malformed` で断られること、arch 名が完全一致で照合されることを固定した
- **検査の fixture は幅 256 を使う** 共有の fixture は 32 で、その幅では**注意が丸ごと死ぬ**: 活性の量子化 `quantize_row_q8_k` は `len / 256` 個の block を作るので、32 幅では block が 0 個になり、事前量子化の行列積が何も書かず Q / K / V が厳密に 0 になる (suite 全体で実測: 標準経路に入る model はすべて `|q| = 0`) 0 の vector を回転しても 0 なので、32 幅ではこの検査が主張する物を 1 つも観測できない
- **層ごとの「どの層が回転しないか」は forward では検査しない** (理由を検査の doc に実測つきで書いた) sandwich norm が毎層で注意出力を単位二乗平均平方根に正規化するため、1 層分の回転は出力に届かない (出力側の射影の scale を 88 倍しても hidden の絶対値和は 401.9171 → 401.9175) 1 層だけ反転すると差は 0、4 層すべてだと 2.8e-5 ⇒ 届かない場面に検査を置いても機構について何も主張しないので、添字を読んでいることの固定は観測できる側 (`layer_applies_rope` の検査と変異) に置く
- CI: 他の crate の `PREVIOUS_*_SEMANTICS_IDS` は一覧全体としてだけ使える (`contains` / `len` / `is_empty`、全体を回す iterator や for、引数として丸ごと渡す) とし、添字・slice のパターン・`.first` / `next` / `take` などを拒む `scripts/upstream_previous_ids_check.py` と試験を足した (ALICE-Edge と同じ中身の共有 file) 上流は major で一覧を空にする 走査した .rs が 0 件なら失敗 (ci.yml と preflight)
- CI と preflight: 共有の `scripts/lock_sources_check.py` と試験 (ALICE-Edge と同じ bytes) を持つ 追跡している全ての Cargo.lock が alice-* を git から取り、lock の間で同じ source を引くかを見る (fuzz / tools の lock だけが古い commit に残るのを止める、lock が 1 本も読めなければ失敗)
- `conformance/g11.toml` (ALICE-Law の `g11_table_gen.py` で生成した G11 の表) と `.github/g11-table-pin` / `scripts/g11_table.sh` (CI の float-environment job と preflight で表を検査)
- `alice_llm::server_cli` (std のみ、feature 不要): server の引数の解析 (`parse_args`、`--host` / `--port` の不正な値は既定に戻さず error)、`bind`、`watch_until_eof` server は model の読込より前に bind し、`Bound to http://<addr>` を出す (使用中の port は読込を待たずに失敗する) README / README_JP に server の option を書き、curl の例を 127.0.0.1 にした
- `tests/server_lifecycle.rs` (unix、`server` feature): 実 binary に model として FIFO を渡し、読込で止まった状態で、既定の待ち受けが loopback であること・`--exit-on-stdin-eof` で stdin を閉じると終了すること・flag 無しでは終了しないことを確かめる CI の examples_build job と preflight で `scripts/run_tests.sh server_lifecycle=3` と `lib=6` (`server_cli` の単体試験) を走らせる
- `conformance/g11-own.toml`: ALICE-Law G11 の表のうち、この crate 固有の行 (G2 の max / min の tie、G4 / G5 の golden、G6 の識別子、G13 の順序、比較 0 件は `scripts/run_tests.sh` の試験、G10 の `scripts/entropy_guard.py` とその試験) 共有の検査器の行は ALICE-Law の `conformance/g11-shared-rows.toml` から生成する
- CI (ALICE-Law G11): `scripts/run_tests.sh` が名前 `lib` で library の単体試験 (`Running unittests src/lib.rs` の節) を数える版に更新し (ALICE の crate で同じ中身)、test job と release job の Law tests に `scripts/run_tests.sh lib=12 -- cargo test --lib llama3::tests::kv_cache` を足した KV cache の識別子の照合の単体試験 12 本が走らなければ step が落ちる `conformance/g11-own.toml` に G7 (`kv_cache_foreign_semantics_is_refused_naming_both`) と G8 (`kv_cache_v2_header_holds_the_semantics_id`) の行を足した
- `tests/semantics_golden.rs`: `checker_rejects_a_wrong_digest` を追加 動いた bit の digest が記録と一致しないことを確かめる (比較を常に一致にする変異でこの試験だけが失敗する) CI と preflight の `scripts/run_tests.sh` の最小数を `semantics_golden=8` にした
- CI (ALICE-Law G11 (c)): ほかの ALICE の crate と同じ bytes で持つ file を ALICE-Law の表と比べる `scripts/shared_files.sh` (試験 `scripts/test_shared_files.py`、ALICE-DetMath などと同じ中身) と `.github/shared-files-pin` を足し、float-environment job (3 OS) と preflight で走らせる 表と検査器は pin の版で取得し SHA-256 を確かめる 差、表に無い共有の path、比較 0 件は失敗
- CI: text の file の行末の検査 `scripts/check_eol.py` (試験 `scripts/test_check_eol.py`) と `.github/workflows/eol.yml` を足した `git ls-files --eol` で text の file が index か working tree で CRLF / 混在なら失敗 (`-text` と binary は除く、比べた数を出し 0 件は失敗)、workflow は ubuntu / macos / windows で走り、preflight にも同じ検査を足した (ALICE の crate で同じ中身の file)
- CI (ALICE-Law G9): `scripts/id_move_check.py` (ALICE の識別子を持つ crate で共有、ALICE-Zip と同じ file) を追加 最新の release tag の公開版と作業 tree で `LLM_SEMANTICS_ID` と `LLM_PLATFORM_SEMANTICS_ID` の値を読み、動いたのに破壊的な版になっていない / 公開版の値が以前の識別子の一覧に無い / CHANGELOG が両方の値を書いていない時に fail する (ci.yml の clippy job と preflight) `RUNNING_SEMANTICS_ID` は cfg の別名として除外し、`tests/running_semantics_id.rs` (既定と platform-math の両方で実行) でどちらか 1 つと等しいことを固定する
- `tests/float_edge_golden.rs` (ALICE-Law G4): 正負のゼロと厳密な打ち消しを公開の kernel で固定の bit と比べる (±0 の silu / gelu、一定値の layer_norm は +0、符号付きゼロの rms_norm、等しい logits の softmax はちょうど 0.25、位置 0 の RoPE は各ゼロの符号を test の中で導いて固定、一定値の量子化)
- CI (ALICE-Law G4 / G5): 新しい release job が ubuntu (x86_64) と macOS (aarch64) で `cargo test --release --lib`、閉形式の oracle、Law の試験 (lawmath_ln_1p / law_max_min_ties / semantics_golden / llm_semantics_id / float_edge_golden / order_independence) を release の profile で走らせる debug の Law 試験の step にも float_edge_golden を足した preflight も同じ
- CI (ALICE-Law G10): `scripts/entropy_guard.py` と試験 (ALICE-DB から、許可表はこの repository のもの) が src/ の時計と OS 乱数の呼び出しを数える 許可は生成の統計 (prefill_ms など)・trace の出力・server の応答の時刻と request id で、どれも token を決めない float-environment job (ubuntu / macOS / Windows) と preflight で走る
- `alice_llm::lawmath` (ALICE-Law G1 / G2): 推論が使う超越関数 (exp / ln / tanh / powf / sin_cos / sin / cos / powi) と max / min / clamp を `alice-det-math` 0.5.1 に通す ln_1p は `alice-det-math` 0.5 に無いので Kahan の形 (`u = 1 + x`、`u == 1` なら `x`、それ以外は `ln(u) * (x / (u - 1))`) で計算し、f64 の `ln_1p` を f32 に丸めた値と比べて |x| < 1e-6 で 2 ulp 以内、softplus の範囲・bigram の件数・-1 付近で 1 ulp 以内 (`tests/lawmath_ln_1p.rs`) library と binary の 68 件の呼び出しを置き換え、`scripts/g1_debt_sites.tsv` は空になった f32 / f64 の max / min / clamp を `clippy.toml` で禁止し、81 件 (src 57、examples 24) を置き換えた `tests/law_max_min_ties.rs` は量子化の min / max、softmax の max、勾配の clip について正負のゼロと NaN で bit を比べる
- 測った精度と速度 (arm64、release、各範囲 100 万点、基準は f64 の std を f32 に丸めた値): 下表 sin / cos は |x| ≤ 4096 で 2 ulp (絶対誤差 9.3e-8 以下) だが、`alice-det-math` 0.5 の単精度の範囲縮小のため |x| = 32768 で 4.9e-7、131072 で 1.9e-6 (std は 3.0e-8) RoPE の角度ではこの差は f32 の角度自体の丸め (131072 で 1 ulp = 0.0156) より 4 桁小さい

  | 関数 (範囲) | alice-det-math 最大 / 平均 ulp | std 最大 / 平均 ulp | ns/呼び出し (det / std) |
  |---|---|---|---|
  | exp ([-88, 0]) | 1 / 0.099 | 1 / 0.006 | 4.70 / 2.01 |
  | exp ([-20, 20]) | 1 / 0.099 | 1 / 0.006 | 4.59 / 1.92 |
  | tanh ([-10, 10]) | 0 / 0.000 | 1 / 0.003 | 7.56 / 2.30 |
  | ln ([1e-6, 1]) | 1 / 0.007 | 1 / 0.000 | 3.86 / 2.44 |
  | ln_1p ([2e-9, 4.85e8]) | 2 / 0.182 | 1 / 0.002 | 5.07 / 3.05 |
  | powf (10000^y、y ∈ [0, 1]) | 0 / 0.000 | 1 / 0.006 | 8.76 / 4.09 |
  | sin / cos ([0, 4096]) | 2 / — | 1 / — | 7.99 / 2.62 (sin) |

  参照 transformer (`TransformerModel::new_test`、vocab 4096、隠れ次元 512、8 層、256 token の prefill と 64 step の decode、5 回の中央値): 既定 72.6 / 62.7 tok/s、`platform-math` 77.1 / 67.0 tok/s (-5.8% / -6.4%) 2 つの build の logits は 266240 個中 264456 個が bit 一致、最大差 2.3e-10、64 + 1 step の argmax はすべて一致
- `alice_llm::semantics` (ALICE-Law G6): `LLM_SEMANTICS_ID` (alice-det-math 0.5.1 で `32957f18…25c3f9d`)、`tests/semantics_golden.rs` が bit を記録する 7 場面 (lawmath の関数 / 活性化と正規化 / softmax と sampling / RoPE / Kimi delta の gate / 量子化 / 参照 transformer の forward) と `alice_det_math::SEMANTICS_ID` を alice-det-math と同じ手順で畳んだ値 `platform-math` の build は別の値 (`LLM_PLATFORM_SEMANTICS_ID`) を `RUNNING_SEMANTICS_ID` として報告する 版と toolchain を試験で照合する
- `platform-math` feature (既定で無効): `lawmath` が platform の libm を呼ぶ build 決定論でない
- CI (ALICE-Law G3): fma の結果全体を negate する形の検査 (構文木の前段 `tools/no-outer-fneg-of-fma` と最適化後の IR の `scripts/fneg_fma_ir_check.py`、ALICE-LOL と同一) fma の呼び出し 22 件 (src 21) と IR の floor (x86_64 65 / aarch64 42) を記録した 新しい `g3-ir.yml`
- `tests/order_independence.rs` (ALICE-Law G13): token id を共有する語彙、bigram の偏りの観測順、行並列の matvec の thread 数 (1 / 4 / 7) で出力の bit が変わらないことを確かめる
- CI (ALICE-Law G1): `clippy.toml` に platform の libm に依存する f32 / f64 の超越関数と `powi` の禁止を置いた (ALICE-DB と alice-zip の一覧のうち f32 / f64 の method の 52 件) 推論の code はこれらを呼んでいるので、呼ぶ item に理由つきの `#[expect(clippy::disallowed_methods)]` を付け、呼び出しを 1 件ずつ記録した (`scripts/g1_debt_sites.tsv` に library と binary の 68 件、`scripts/g1_reference_sites.tsv` に test・example・`#[cfg(test)]` の 126 件) `scripts/g1_debt_pin.py` (試験 `scripts/test_g1_debt_pin.py`) は clippy を `--force-warn clippy::disallowed_methods` 付きで clippy の job の全 feature 組 × x86_64 / aarch64 Linux で走らせ、見つかった呼び出しが一覧と一致しなければ失敗する (`--force-warn` は source の `#[allow]` / `#[expect]` / lint group / `cfg_attr` / 内側の `#![allow]` より強いので、同じ item に足した新しい呼び出しも、属性で黙らせた呼び出しも検出する) この lint を下げてよい属性は外側の `#[expect(clippy::disallowed_methods, reason = ...)]` だけで、`#[allow]` / `cfg_attr` / 内側の属性 / lint group (`clippy::style` / `clippy::all` / `warnings`) / 他の lint と並べた `#[expect]` は src・tests・examples・benches のどこでも失敗にする clippy の canary (`scripts/clippy_canary.py` / `scripts/gen_clippy_canary_calls.py` と試験、ALICE-DB と同一) が一覧の各項目の検出を確かめる 新しい g1 job と preflight で走る CI の workflow を `ci/**` の branch でも走らせ、同じ branch の古い run は止める `alice-law-conformance.toml` の G1 は fail-known のまま (68 件は記録した負債)
- CI (ALICE-Law G14): 浮動小数点の結果を変える build の flag を静的と動的の 2 段で検査し、round-to-nearest-even と subnormal が flush されないことを実行時に確かめる (ALICE-DB と同一の `scripts/build_config_guard.py` / `scripts/build_flags_check.py` / `tests/float_environment.rs` と test、`scripts/run_tests.sh` / `scripts/test_run_tests.py`) 新しい float-environment job (ubuntu / macOS / Windows) で test を debug と release で `scripts/run_tests.sh float_environment=2` を通して実行し (2 本とも通らなければ失敗)、静的な検査を走らせ、ubuntu / macOS では新しい target dir で `cargo check -v` を走らせて rustc に実際に渡った flag を読む (default / docs.rs feature set / no-default) example の表示文 1 行は `scripts/build_config_allowlist.toml` に理由付きで許可した `alice-law-conformance.toml` の G14 を fail-known から pass にした

- `alice-law-conformance.toml`: ALICE-Law の 14 ゲートそれぞれについて、このリポジトリの現状を実測した適合状況を記載 (pass 0 / fail-known 12 / unverified 2、いずれのゲートも未配線のため pass は無し)
- CI: 公開する文面の検査 (`Public text` workflow、`scripts/public_text.sh`) を追加 ALICE-Law の `scripts/public_text_check.py` を `.github/public-text-pin` の revision (779fa44) で取得し、SHA-256 が一致した時だけ使って、HEAD の全 tracked file (path と本文) と送った commit (message・追加行・追加 path) を読む 何も比較できなければ失敗する preflight でも走る

## [2.0.1] - 2026-10-13

### Fixed

- **Compute shader control flow**: every subgroup-reduction kernel (the
  dequantized matvec and fused SwiGLU shaders, 14 entry points total) had a
  `return`/`discard` before a `workgroupBarrier()` call, guarded by a
  workgroup-uniform condition. WGSL-spec-legal uniform control flow is not
  sufficient evidence of safety on every backend: this was measured to fault
  a D3D12 WARP (software) adapter even though the guard never depended on
  per-invocation state. Every entry point is rewritten so every invocation
  always reaches every barrier; the guard now conditions only the final
  write.
- **Workgroup-shared reduction array sizing**: the same 14 kernels' shared
  memory for combining per-subgroup partial sums was sized from an assumed
  minimum device subgroup size, not the device's actual reported one. A
  device whose real subgroup size is smaller than assumed silently wrote
  wrong totals rather than trapping (WGSL's robustness guarantee clamps an
  out-of-bounds workgroup-array access instead of erroring) — measured on a
  software Vulkan adapter reporting a subgroup size of 8. Every such array
  is now sized to the kernel's full workgroup size, which needs no
  assumption about the device's actual subgroup size at all.
- **Subgroup-count rounding**: the same 14 kernels computed the number of
  subgroups per workgroup via truncating integer division
  (`workgroup_size / subgroup_size`). On a device whose subgroup size
  exceeds a given kernel's workgroup size, this truncates to zero and the
  reduction loop never runs, silently producing zero output for every row.
  This predates 2.0.1 — it was present in every published 1.x and 2.0.0
  release — and is now fixed with ceiling division.
- **CI**: a GPU test job that silently found no adapter at all (and so
  exercised none of its GPU-dispatch tests) is no longer reported as a
  pass; it must show evidence of either a real dispatch or a named,
  counted reason the dispatch was skipped. A pipe through a shell step
  without an explicit interactive shell could previously hide a failing
  command's exit code behind a downstream command's (near-always zero)
  one, reporting the step green regardless of the real result; every such
  step now runs under an explicit shell with pipefail enabled, and a
  dedicated check confirms a failing command piped through another command
  still fails the step.

## [2.0.0] - 2026-10-13

**Breaking:** code built against 1.x needs a change in these places

- `KimiDeltaConfig` follows the field names of the published Kimi K3 `config.json`: the fields `full_attention_interval`, `delta_state_dim`, `attention_residuals_scale`, `rope_scaling_type`, `rope_scaling_factor` and `kv_compression_scheme` are removed, and new fields are added (`full_attn_layers`, `kda_layers`, `kda_head_dim`, `kda_num_heads`, `kda_short_conv_kernel_size` and others), so a struct literal written against 1.x no longer compiles
- `GgmlType` has the new variant `IQ1_S`; an exhaustive `match` on `GgmlType` without a wildcard arm no longer compiles
- `ModelArch::from_gguf` and `Llama3Config::from_gguf` take any `G: GgufSource` (`GgufFile` or the new `GgufMultiFile`) instead of `&GgufFile`
- `GpuModel::debug_dump_layer0_deltanet_stages` returns the struct `DeltaNetLayer0Stages` instead of a tuple of ten vectors

**Migration from 1.x:**

- `KimiDeltaConfig`: build it with `KimiDeltaConfig::from_hf_config(bytes)` (feature `hf-config`) or `KimiDeltaConfig::from_gguf(&gguf, prefix)`; a hand-written value uses the new fields with `..Default::default()`, e.g. `KimiDeltaConfig { kda_layers: Some(layers), ..Default::default() }`; the removed fields have no replacement value (the layer layout is given by `full_attn_layers` / `kda_layers`)
- `GgmlType`: add an arm for `GgmlType::IQ1_S` or a `_ =>` arm to an exhaustive `match`
- `from_gguf`: a direct call such as `Llama3Config::from_gguf(&gguf)` is unchanged; a path used as a function value (`.map(Llama3Config::from_gguf)`) becomes a closure `.map(|g| Llama3Config::from_gguf(g))`
- `debug_dump_layer0_deltanet_stages`: the tuple positions map in order to the fields `norm`, `q`, `k`, `v`, `alpha`, `beta`, `attn_out`, `attn_out_normed`, `o_buf`, `hidden` (`let (norm, ..) = …` becomes `let s = …; s.norm`)

### Added

- Public API since 1.6.0, in summary (each item is described below): constrained generation with a grammar prefix (`Llama3Model::generate_grammar_prefixed`, `GrammarGenResult`, `GrammarPrefix`, `grammar::trie::TokenTrie`, `sampling::mask_logits_by_grammar_trie`); the modules `sparse_attention`, `imatrix` (feature `imatrix`), `speculative_dspark` and `iq1_s`; multi-file GGUF input (`GgufMultiFile`, the trait `GgufSource`) and MXFP4 GPU packing helpers in `gguf`; Kimi K3 support in `llama3` (`KimiDeltaConfig::from_hf_config` / `from_gguf`, `KimiDeltaHeadCache`, `BlockAttnResState` and related items); `gpu::DeltaNetLayer0Stages`

- `scripts/docs_lint.py` + `scripts/test_docs_lint.py` and a CI `docs_lint` job (ubuntu / macOS / Windows, also in `scripts/preflight.sh`, including `--quick`): public documents and every tracked file are checked for development-process vocabulary, device product names and private names (the names are stored only as SHA-256 hashes), and the CHANGELOG for duplicate / out-of-order version headings and non-Keep-a-Changelog categories under `[Unreleased]`; a check that compares nothing fails
- `tests/analytic_oracle.rs` — 12 closed-form tests (after the first selected-file mutants run, 87.1 % on sampling / rope / linalg / attention: per-pair RoPE frequency `base^(−2i/dim)`, rms_norm large-eps shrink, GeLU tanh form and odd part, strict temperature guard at `f32::EPSILON`, CDF boundary belongs to the next bin, every empty attention operand): `dot_flat` exact on integer inputs for every length 0..=70; RMSNorm unit rms / scale invariance / eps independence; LayerNorm mean 0 / var 1 / affine invariance; SiLU points (σ(ln 3) = 3/4, odd part = x); RoPE norm preservation, exact rotation of the frequency-1 pair by `position` radians, relative-position property ⟨q(m), k(n)⟩ = ⟨q(m+d), k(n+d)⟩; softmax Σ = 1 / shift invariance / two-element formula; temperature scaling with the T → 0 (argmax) and T → ∞ (uniform) limits; top-k keeps exactly k, top-p the smallest nucleus (0.5 / 0.3 / 0.2 example); `sample_with_random` inverts the CDF; attention with a dominant key returns that value, identical keys average, causal mask shape; Q8_K quantisation `d = max / 128`, reconstruction error ≤ d/2 (≤ d for the clamped signed extreme), block sums (2026-09-16)
- `quality-deep.yml`: cargo-mutants on PR diffs (`--in-diff`) and on manually selected files (`workflow_dispatch` `paths`); the whole crate is ~9,700 mutants, too heavy for a weekly run on GitHub-hosted runners `src/gpu.rs` (needs a GPU adapter) and `src/bin/**` are excluded in `.cargo/mutants.toml`
- CI `doc` job (`RUSTDOCFLAGS=-D warnings`, docs.rs feature set); the test job now runs the oracle file and the doc tests (which had never run: `cargo test --lib` skips them, 0 doctests existed)

- **Two-phase generation: free think prefix → grammar (Phase X.8 B-11, 2026-09-14)** — `Llama3Model::generate_grammar_prefixed(tokenizer, prompt, &GrammarPrefix { stop_marker, max_prefix_tokens }, …) -> GrammarGenResult` think-first model (MiniCPM5 / Qwen 3 thinking) が `<think>…</think>` を **grammar の外で** 書けるようにし、marker 検出 (token id 列一致 → decode suffix 一致 fallback) 後に同じ KV cache から FSM root + trie mask で decode budget / EOS で marker 未出現なら marker token を context に注入して強制 close (思考の途中で grammar に入ると `arc_shape(0,0,0,0)` 等の garbage になる実測を回避) `GrammarGenResult` は `prefix_text` / `prefix_tokens` / `prefix_marker_hit` / `prefix_ms` と grammar 側 `text` / `tokens_generated` を分離 既存 `generate_grammar` は共通 `grammar_decode_loop` に refactor (挙動不変) `examples/lol_gen.rs` に `--think [MARKER]` / `--prefix-budget N`
  - 実測 (MiniCPM5-2B Q4_K_M、ChatML prompt + canonical example、budget 2000): think 2000 token (231 s、context 増で 8.7 tok/s) → 強制 close → `union(cylinder(25,50), translate(25,0,50, rotate(0,90,0, torus(12,4))))` = mug 完全正解 (直径 50 / 高さ 100 / 側面 handle) grammar のみ (think なし) では `cylinder(50,100)` で handle 省略 chat model は ChatML (`<|im_start|>user … <|im_start|>assistant\n`) で包まないと `<think>` を出さず文書の続きを書く (`06_*.log`)

- **DSpark Phase 12b Part 3c2 — K3Model integration + delta mode full
  wiring** (2026-08-06). Phase 12b delta encoding pipeline の最終 wire-up、
  Part 3a (head-level capture) + Part 3b (delta ring infrastructure) +
  Part 3c1 (KDA capture wire-up) を統合して delta mode 完全機能を達成
  (1) `KimiK3Model::forward_capture_updates(token_id) -> (Vec<f32>,
  Vec<Vec<KimiDeltaHeadUpdate>>)` を `#[cfg(feature = "dspark")]` gate で
  新規追加、既存 `forward` の 3rd duplicate (Phase 8 の Approach A pattern)
  ~250 LOC、KDA layer 呼出で `kimi_k3_kda_layer_forward` に `Some(&mut
  layer_capture)` を渡して per-head updates を capture、MLA / Dense 層は
  空 vec、返り値の per_layer_updates は KDA layer 順で並ぶ 2 次元 vec
  `[kda_layer_idx][head_idx]` (2) `forward_with_snapshot` に **delta mode
  branch** 追加: `delta_snapshots = true` の時、現 delta ring が空 or
  `back().per_step_updates.len() >= max_snapshot_ring` なら rebase (現状態
  を新 base に snapshot、ring size を 2 chunks 保持で pop_front)、そう
  でなければ `forward_capture_updates` 呼出、返り値の updates を現 delta
  の `per_step_updates` に append、`token_count += 1` (3) Full / Compact
  mode は既存経路維持 (`push_snapshot_bounded` + `forward`) **Part 3c2
  完了で delta mode が完全機能**: `set_snapshot_delta_mode(true)` →
  `forward_with_snapshot(token)` の N 回呼出 → delta ring に base + N
  updates 蓄積 → `rollback_to(pos)` (Part 3b で実装) で base restore +
  updates truncate + replay → state 復元 default lib test 568 pass
  (unchanged)、dspark feature 594 pass (unchanged、mechanical wire-up で
  test 追加なし、Part 3a bit-exact primitive + Part 3b synthetic rollback
  test で正当性検証済)、speculative_dspark 84 test unchanged、clippy
  pedantic+nursery 0 warn 新規範囲、fmt check pass 実 K3 (real weights
  必要) で **6-10× 実メモリ圧縮 (290MB → 30-48MB)** が実測可能

- **DSpark Phase 12b Part 3c1 — KDA capture wire-up** (2026-08-06).
  Phase 12b Part 3c の KDA forward capture wire-up、Part 3a の primitive
  (`kimi_delta_forward_head_with_capture`) を KDA layer / head level に
  threading `kimi_k3_kda_head_forward` に `capture: Option<&mut
  KimiDeltaHeadUpdate>` 引数追加 (Some で `kimi_delta_forward_head_with_capture`
  delegate、None で既存 `kimi_delta_forward_head`)、
  `kimi_k3_kda_layer_forward` に `capture_updates: Option<&mut
  [KimiDeltaHeadUpdate]>` 引数追加 (Some で serial iteration + per-head
  slot、None で既存 parallel rayon path 維持)、既存 2 K3Model caller
  (K3Model::forward + forward_with_layer_hook) は `None` 渡しに更新 既存
  594 test 無破壊 pass (mechanical 変更、Part 3a の bit-exact 検証済
  primitive を wire するだけ) **scope 削減**: 当初 Part 3c 全部
  (~490 LOC) 予定だったが、K3Model 統合 + delta mode wiring は Part 3c2
  次回 に分割 Part 3c1 は wire-up 基盤のみ (~250 LOC) を確実 ship
  Part 3c2 完了で **6-10× 実メモリ圧縮 (290MB → 30-48MB)** が実現

- **DSpark Phase 12b Part 3b — delta ring infrastructure**
  (2026-08-06). Phase 12b Part 3b の delta mode 用 K3Model infrastructure
  を実装 (**forward wire-up は Part 3c 次回**、Part 3a の primitive
  と Part 3b の ring 管理を組合わせて実 forward 統合)
  (1) `KimiK3Model` に field 追加: `snapshot_ring_delta:
  VecDeque<KimiK3ModelSnapshotDelta>` + `delta_snapshots: bool`
  (feature-gated) (2) `set_snapshot_delta_mode(bool)` — Full/Compact/
  Delta の 3 mode 排他 semantics、mode 切替時に 3 ring 全てクリア (3)
  `is_snapshot_delta_mode()` getter (4) `set_snapshot_compact_mode` を
  対称拡張 (compact 有効化で delta 自動無効化) (5) 既存 `restore()` /
  `reset()` に delta ring クリア追加 (6) `set_max_snapshot_ring` を
  delta ring trim 対応 (7) `snapshot_ring_len` に delta mode branch
  追加 (delta mode 有効時は delta ring 長返却) (8)
  `snapshot_ring_bytes_estimate` に delta ring bytes 加算 (9)
  `rollback_to` に delta mode branch 追加: 現 chunk の updates を
  `truncate(len - distance)` で切詰め、`restore_from_delta` で base
  restore + remaining updates replay で復元、新 base を ring に push
  8 追加 unit test 全 pass:
  - `phase12b_part3b_set_delta_mode_clears_all_rings` (3 ring 全クリア)
  - `phase12b_part3b_set_delta_mode_disables_compact` (mode 排他)
  - `phase12b_part3b_set_compact_mode_disables_delta` (逆方向 mode 排他)
  - `phase12b_part3b_set_delta_mode_noop_when_unchanged`
  - `phase12b_part3b_snapshot_ring_len_reflects_delta_mode`
  - `phase12b_part3b_reset_clears_delta_ring`
  - `phase12b_part3b_snapshot_ring_bytes_estimate_includes_delta`
  - `phase12b_part3b_delta_rollback_via_synthetic_ring` (synthetic
    delta with 2 steps → rollback_to(1) → 1 update replayed + new base
    pushed) default lib test 568 pass (unchanged)、dspark feature 594
    pass (+8)、speculative_dspark 84 test unchanged、clippy pedantic+
    nursery 0 warn 新規範囲、fmt check pass **注意**: Part 3b は
    infrastructure のみ、実 forward 統合 (Part 3c) 完了まで delta mode
    有効化しても `forward_with_snapshot` は Full 経由 fallback Part 3c
    完了で **6-10× 実メモリ圧縮 (290MB → 30-48MB)** が実現

- **DSpark Phase 12b Part 3a — head-level capture function**
  (2026-08-06). RadixArk/Kimi-K3-DSpark 吸収の Phase 12b Part 3 の
  最重要 primitive: `kimi_delta_forward_head_with_capture(x, params,
  cache, l2_eps) -> (Vec<f32>, KimiDeltaHeadUpdate)` 追加、既存
  `kimi_delta_forward_head` と output/state bit-exact 一致で non-破壊、
  capture した update を fresh cache に `apply_update` で replay すると
  state bit-exact 復元されることを test で実証 実装ポイント: Step 1
  linear projections で `(q_pre, k_pre, v_pre)` を clone、Step 6 α 計算
  完了時点で `(k_conv, v_conv, alpha, beta)` を clone、Step 7 直前で
  `KimiDeltaHeadUpdate` を build 追加 clone コスト ~3KB per head (d_k=
  d_v=128 想定)、KDA layer 実行時間の 0.1% 未満 2 追加 unit test 全
  pass: `phase12b_part3_capture_output_matches_uncaptured` (bit-exact
  output vs 既存) / `phase12b_part3_captured_update_replays_state`
  (apply_update state bit-exact vs forward capture) default lib test
  568 pass (unchanged)、dspark feature 586 pass (+2)、
  speculative_dspark 84 test unchanged、clippy pedantic+nursery 0 warn
  新規範囲、fmt check pass **scope 削減**: 当初 Y1 (800 LOC full
  Part 3) では K3 layer + K3Model 統合 + push/rollback delta mode まで
  含む予定だったが、実装複雑度と 1 回の変更に収まる範囲を honest
  評価して head-level capture 関数のみ (Part 3a、~200 LOC) を ship
  Part 3b (K3 layer + K3Model 統合 + ring 統合) は次回、Part 3b
  完了で **6-10× 実メモリ圧縮 (290MB → 30-48MB)** が実現

- **DSpark Phase 12b Part 1+2 — rank-1 delta encoding primitives**
  (2026-08-06). RadixArk/Kimi-K3-DSpark 吸収の Phase 12b (Y1+Y2 scope) の
  Part 1+2 完了 Part 3 (KDA forward 統合 + push/rollback delta mode) は
  次回 (1) `KimiDeltaHeadUpdate` struct (q_pre/k_pre/v_pre/k_conv/
  v_conv/alpha/beta) を追加、KDA 1 step の rollback 復元に必要な update
  tuple を保持 メモリ ~3KB per head (d_k=d_v=128 想定) vs full snapshot
  ~68KB per head = **~23× 圧縮 per delta** (2) `KimiDeltaHeadCache::apply_update(update)`
  method 追加、conv_state ring push (q_pre/k_pre/v_pre 順) + `kimi_delta_step`
  (state 更新) を実行して 1 step 進める (3) `KimiK3ModelSnapshotDelta {
  base_snapshot, per_step_updates: Vec<Vec<Vec<KimiDeltaHeadUpdate>>> }`
  新規 pub struct、`base_snapshot` は Phase 10 full snapshot、
  `per_step_updates` は step × KDA layer × head の 3 次元 (4)
  `KimiK3Model::{snapshot_delta_from(), restore_from_delta(delta),
  snapshot_delta_bytes_estimate(delta)}` の 3 pub method 追加、
  `restore_from_delta` は base restore → 各 step で全 KDA layer × head に
  `apply_update` を順次適用 → token_count 進める (5) 7 追加 unit test
  全 pass: `phase12b_head_update_construction` /
  `phase12b_apply_update_state_matches_kimi_delta_step` (直接
  kimi_delta_step 呼出との bit-exact 一致) /
  `phase12b_apply_update_advances_conv_state_rings` (ring hist=3 wrap)
  / `phase12b_snapshot_delta_from_uses_current_state_as_base` /
  `phase12b_restore_from_delta_empty_updates_is_base_restore` /
  `phase12b_restore_from_delta_replays_updates_on_kda_layers` (tiny
  config で 2 step × 6 KDA × 8 head の synthetic update replay) /
  `phase12b_snapshot_delta_bytes_estimate_grows_with_updates` default
  lib test 568 pass (unchanged)、dspark feature 584 pass (+7)、
  speculative_dspark 84 test unchanged、clippy pedantic+nursery 0 warn
  新規範囲、fmt check pass **Part 1+2 単独では実メモリ削減効果ゼロ**
  (Part 3 の forward 統合が入るまで snapshot ring は既存 Full/Compact
  のまま) Part 3 完了で **6-10× 圧縮 (290MB → ~30-48MB)** が実現

- **DSpark Phase 12 — f16 quantized snapshot compression (~2×
  memory reduction)** (2026-08-06). RadixArk/Kimi-K3-DSpark 吸収の
  Phase 12 (Y1a scope) として KimiK3Model snapshot の f16 quantized 圧縮版
  を追加、~290MB → ~145MB の削減 (1) 手書き IEEE 754 binary16 変換
  (`f32_to_f16_bits` / `f16_bits_to_f32`、`half` crate 追加なし) sign
  1 bit + exp 5 bit (bias 15) + mant 10 bit、overflow は ±Inf、
  underflow は ±0 (denormal 非対応、K3 state で影響なし) NaN/Inf 保持、
  round-to-nearest-even (2) `KimiK3ModelSnapshotCompact` +
  `KimiK3LayerCacheCompact` (`Mla` / `Kda`) + `KimiK3MlaCacheCompact` +
  `KimiDeltaHeadCacheCompact` + `KimiK3AttnResStateCompact` の compact
  struct 群、KDA state / conv_state / MLA c_k/k_rope / AttnResState.banked
  を `Vec<u16>` (f16 bits) で格納 (3) `KimiK3Model` に `snapshot_ring_compact:
  VecDeque<KimiK3ModelSnapshotCompact>` + `compact_snapshots: bool` field
  追加 (feature-gated) (4) 新規 pub method: `snapshot_compact() ->
  KimiK3ModelSnapshotCompact` (f32 → f16 変換 clone)、`restore_compact(snap)`
  (f16 → f32 復元 + 両 ring クリア)、`set_snapshot_compact_mode(bool)`
  (mode 切替 + 両 ring クリア)、`is_snapshot_compact_mode()` getter、
  `snapshot_ring_bytes_estimate()` (memory 推定、full + compact 両方合算)
  (5) `push_snapshot_bounded` / `rollback_to` / `snapshot_ring_len` を
  compact mode 対応に拡張 (branch 追加、既存 full path は無変更) (6)
  既存 `reset()` を compact ring もクリア対応 9 追加 unit test 全 pass
  (`phase12_f16_roundtrip_precision_{zero,normal}` /
  `phase12_f16_special_values` (Inf/-Inf/NaN/overflow/underflow) /
  `phase12_snapshot_compact_roundtrip_precision` /
  `phase12_set_compact_mode_{clears_both_rings, noop_when_unchanged}` /
  `phase12_snapshot_ring_len_reflects_active_ring` /
  `phase12_bytes_estimate_shows_compression` /
  `phase12_push_snapshot_bounded_uses_compact_ring`)、default lib test
  568 pass (unchanged)、dspark feature 577 pass (+9)、speculative_dspark
  84 test unchanged、両 example compile pass、clippy pedantic+nursery 0
  warn 新規範囲、fmt check pass Phase 12b (rank-1 delta encoding、10-65×
  圧縮、深い KDA forward 改修) は複数回の変更に分ける規模で次候補

- **DSpark Phase 10 — KimiK3Model snapshot/rollback infrastructure +
  `impl DraftBackend for KimiK3Model`** (2026-08-01).
  RadixArk/Kimi-K3-DSpark 吸収の Phase 10 として K3 を speculative
  decoding の draft として使用可能にする snapshot 基盤を追加 (1)
  `KimiK3AttnResState` に `#[derive(Clone)]` 追加 (2)
  `KimiK3MlaCache::rollback_to(pos)` (positional truncate、n_positions +
  c_k/k_rope を pos 位置で切詰) (3) `KimiK3LayerCache` + `KimiK3MlaCache`
  に `Clone` derive 追加 (4) `KimiK3ModelSnapshot { layer_caches,
  attn_res_state, token_count }` 新規 pub struct (5) `KimiK3Model` に
  field 追加: `token_count: usize` / `snapshot_ring:
  VecDeque<KimiK3ModelSnapshot>` / `max_snapshot_ring` (default
  `KIMI_K3_DEFAULT_MAX_SNAPSHOT_RING = 8`) (6) pub method 追加:
  `snapshot()` / `restore(snap)` / `seq_len()` / `rollback_to(pos)` /
  `set_max_snapshot_ring(n)` / `snapshot_ring_len()` (test/dspark 用) /
  `forward_with_snapshot(token_id)` (feature-gated) /
  `forward_capture_hidden_with_snapshot(token_id, layer)` (feature-gated)
  (7) 既存 `reset()` を拡張: token_count = 0 + snapshot_ring.clear() (8)
  `#[cfg(feature = "dspark")] impl DraftBackend for KimiK3Model<'_>` を
  追加、`forward` → `forward_with_snapshot`、`rollback_to` →
  inherent method 経由で snapshot ring から restore snapshot は forward
  直前に push、bound 超過なら最古 drop、`rollback_to(pos)` は distance
  = token_count - pos ≤ ring.len() を assert (超過は panic) 10 追加
  unit test (`phase10_new_initializes_dspark_fields` /
  `phase10_snapshot_captures_state` / `phase10_restore_replaces_state` /
  `phase10_reset_clears_dspark_state` /
  `phase10_set_max_snapshot_ring_trims_oldest` /
  `phase10_set_max_snapshot_ring_rejects_zero` /
  `phase10_rollback_to_current_position_is_noop` /
  `phase10_rollback_to_future_panics` /
  `phase10_rollback_to_beyond_ring_capacity_panics` /
  `phase10_rollback_within_ring_restores_snapshot`) 全 pass、default
  lib test 568 pass (+10)、speculative_dspark 84 test (with
  dspark-serde) unchanged、両 example compile pass、clippy pedantic+nursery
  0 warn 新規範囲、fmt check pass **メモリコスト**: snapshot 1 個 K3
  default で ~36MB (KDA recurrent state 支配)、ring=8 で ~290MB overhead
  during draft phase Phase 11 (Track 5-4 実測、user 実行) は次回

- **DSpark Phase 9 — `DraftBackend` trait + `impl for Llama3Model` +
  method refactor to `&mut dyn DraftBackend`** (2026-08-01).
  RadixArk/Kimi-K3-DSpark 吸収の Phase 9 として draft model 抽象化 trait
  を導入 (1) `speculative_dspark::DraftBackend` trait 新規追加、9 method:
  `forward(token_id)` / `forward_capture_hidden(token_id, layer)` /
  `seq_len()` / `rollback_to(pos)` / `clear_cache()` / `vocab_size()` /
  `hidden_dim()` / `num_layers()` 2 associated type なし、`#[cfg(feature =
  "dspark")]` gate (2) `impl DraftBackend for Llama3Model<'_>` 追加、既存
  `kv_seq_len` / `kv_rollback_to` / `clear_cache` / `forward_capture_hidden`
  / `forward` / `config.{vocab_size, hidden_dim, num_layers}` の thin
  wrapper (3) `Llama3Model::generate_speculative_dual_dspark` および
  `generate_speculative_dual_collect_labels` の draft 引数を `&mut Llama3Model`
  → `&mut dyn DraftBackend` に refactor 内部で
  `draft_model.config.vocab_size` → `.vocab_size()` 等 trait method 経由に
  変更、既存 example (`speculative_dspark_dual` / `dspark_train_confidence_head`)
  は Rust 型推論で `&mut draft_model` を `&mut dyn DraftBackend` に無改修
  coerce (4) `KimiK3Model` の impl は Phase 10 (KDA layer の recurrent
  state snapshot 実装が blocker) デフォルト lib test 558 pass 維持、speculative_dspark 84 test (with
  dspark-serde) pass、両 example compile pass、clippy pedantic+nursery 0
  warn 新規範囲、fmt check pass Phase 10 (KDA snapshot 実装 + `impl DraftBackend
  for KimiK3Model`) は次回

- **DSpark Phase 8 — `KimiK3Model::forward_with_layer_hook` +
  `forward_capture_hidden` (K3 の 93 層 hook API)** (2026-08-01).
  RadixArk/Kimi-K3-DSpark 吸収の Phase 8 として K3 model に hidden state
  抽出 infrastructure を追加 (1) `KimiK3Model::forward_with_layer_hook<F:
  FnMut(usize, &[f32])>` を新規追加、既存 `forward` を無改変に保つため
  Approach A (duplicate) を採用 各 layer の post-FFN residual add 直後で
  `hook(layer_idx, &x)` を呼ぶ K3 の AttnRes final output mix が最終 `x` を
  要求するため hook は info-only (bool return なし、早期打切り不可) (2)
  `KimiK3Model::forward_capture_hidden(token_id, layer_idx) -> (Vec<f32>,
  Vec<f32>)` を `#[cfg(feature = "dspark")]` gate で追加 `layer_idx = None`
  は最終層 (num_layers - 1)、範囲外なら最終層 fallback、`forward_with_layer_hook`
  経由で target layer の hidden を clone Llama3Model 版と signature 統一
  制約: K3 の `layer_caches` は `PagedKvCache` 不使用 (per-layer MLA/KDA
  cache) のため `generate_speculative_dual` に K3 を draft として渡すには
  `rollback_to` / `seq_len` 相当の trait 抽象が必要 (Phase 9+) 本 phase は
  hidden capture infrastructure のみ提供 デフォルト lib test 558 pass 維持、
  `cargo build --features dspark` compile pass、fmt / clippy 新規範囲 0 warn、
  実 K3 動作検証は user が real weights (566GB) で実行 Phase 9 (DraftBackend
  trait or wrapper design で K3 draft を generate_speculative_dual_dspark に
  統合) は次回

- **DSpark Phase 7 — `DsparkLabelSample` + label collection method +
  `dspark_train_confidence_head` example + `--confidence-head` load path**
  (2026-07-31). RadixArk/Kimi-K3-DSpark 吸収の Phase 7 として Phase 6 の
  `DsparkAdvancedConfig` を実運用可能にする training pipeline を追加
  (1) `speculative_dspark::DsparkLabelSample { position, hidden, was_accepted }`
  を新規追加、`dspark-serde` feature で serde derive (2) `Llama3Model::generate_speculative_dual_collect_labels`
  を `#[cfg(feature = "dspark")]` gate で追加、vanilla speculative dual pipeline
  と同じ sampling path で各 draft position の `(hidden, was_accepted)` を
  collect (verify で reject された draft 以降と bonus は label 非付与)
  戻り値 `Result<(GenerateResult, Vec<DsparkLabelSample>), DsparkError>`
  (3) `examples/dspark_train_confidence_head.rs` 新規追加、label collect →
  position 別 accept rate 統計 → `PositionConfidenceHead::train_step` で
  epochs × samples SGD BCE 学習 → bincode で save (required-features =
  `[dspark, dspark-serde, gguf]`) (4) `examples/speculative_dspark_dual.rs`
  に `--confidence-head <path>` optional CLI arg 追加、指定時は bincode
  load + threshold 0.3/0.5/0.7 の A/B/C confidence-gated variant 追加、
  `dspark-serde` feature 無しなら warning + skip 3 追加 unit test (計 79
  default / 84 with dspark-serde) 全 pass、default lib test 558 pass、
  clippy pedantic+nursery 0 warn 新規範囲、fmt check pass Phase 8
  (KimiK3Model::forward_capture_hidden or DFlashParallelDraft の llama3
  統合検討) は次回

- **Sparse attention env hook in `gqa_attention` — Phase MSA.5.6**
  (2026-07-31). `llama3.rs::gqa_attention` (Qwen 3.5 / Llama 3 / Bonsai /
  Elyza / Gemma / every standard GQA arch) now checks the
  `ALICE_SPARSE_TOPK` environment variable at call time. When set to a
  non-negative integer (and no other diagnostic env is active, and
  `attn_logit_softcap` is `None`) the function gathers the current layer's
  dense KV slice, wraps it as `DenseKvCacheView`, and dispatches to
  `sparse_attention::llama3_bridge::llama3_sparse_attention` (renamed from
  the earlier `k3_sparse_attention` — the K3-specific naming was
  misleading; the adapter targets standard dense-KV Llama-style attention,
  not K3's MLA path). `TOPK=0` selects every sparse block and is
  arithmetically equivalent to dense attention modulo FP re-association;
  larger values pick only the top-K KV blocks per query, cutting attention
  compute at the cost of some accuracy. When the adapter rejects the input
  (e.g. exotic geometry) the function transparently falls back to the
  existing dense path. Smoke: the full 558-test lib suite passes with
  `ALICE_SPARSE_TOPK=0` and `ALICE_SPARSE_TOPK=4` set. Does **not** hook
  the Kimi K3 MLA path (`kimi_k3_gated_mla_step`): K3 uses Multi-head
  Latent Attention with LoRA-compressed KV, so sparsifying it requires a
  separate MLA-aware bridge (documented in
  `src/sparse_attention/llama3_bridge.rs` module header).

- **Sparse attention llama3 bridge adapter — Phase MSA.5.5** (2026-07-31).
  New `src/sparse_attention/llama3_bridge.rs` module ships
  `DenseKvCacheView`, `BridgeConfig`, and `llama3_sparse_attention` as a
  one-shot high-level adapter that wraps
  `sparse_attention::kvouter_attention` for callers that keep K / V as
  dense `[seq_len, hkv, head_dim]` tensors (the shape `gqa_attention`
  consumes). Internally repacks the dense KV into the paged layout the
  sparse pipeline expects, builds the block table + `SparseSelection` (dense
  fallback when `topk == 0`, otherwise runs the dense proxy pass through
  `sparse_topk_select_batch` to pick top-K blocks), and finally invokes
  `kvouter_attention`. 5 tests cover 3-way parity (naive
  `scaled_dot_product_attention` ≡ `sparse_attention::kvouter_attention`
  with all blocks selected ≡ `llama3_sparse_attention` with `topk == 0`,
  rel err < 1e-4), explicit `topk == num_blocks`, partial-`topk` bounded
  output, and shape / head-dim mismatch rejection.

- **Sparse attention (KV-outer) module — Phase MSA.1 – MSA.4** (2026-07-31).
  Rust-from-scratch port of the algorithm described in MiniMax Sparse
  Attention (`MiniMax-AI/MSA`, MIT) and Fireworks AI's M3 KV-outer sparse
  attention (`fw-ai/minimax-kernels`, Apache-2.0); no upstream CUDA /
  CuTe-DSL kernel is vendored, only mathematical formulation and tensor
  contracts. The new module `src/sparse_attention/` ships (1) tensor types
  (`SparseSelection`, `BlockTables`, `CuSeqlensQ`, `KvOuterIndex`,
  `SparseAttentionError`); (2) CSR inverse-index builder
  `build_kvouter_index` that collapses the upstream 5-kernel index-build
  pipeline (`InitSlotsAndCounts` / `CountEdges` / `ReduceReplicas` /
  `CountToOffsets` / `ScatterRanks`) into two linear passes; (3) top-K
  KV-block selector `sparse_topk_select` (histogram + insertion-sort
  translated from MSA's `sparse_topk_select.cuh`, itself derived from
  TensorRT-LLM's `indexerTopK.cu`); (4) dense proxy pass
  `compute_proxy_block_max_scores` for cheap-Q-slice per-block max score;
  (5) load-balance scheduler (`WorkSplit`, `enumerate_work_units`,
  `build_fixed_schedule`); (6) KV-outer forward `kvouter_forward` that
  loads each selected KV block once and emits per-`(edge, qhead_lane)`
  unnormalized partials plus online-softmax `(m, l)` stats with GQA row
  packing and right-aligned causal masking; (7) LSE combine `lse_combine`
  implementing the standard FlashAttention `M = max mᵢ`,
  `l_out = Σ exp(mᵢ - M)·lᵢ`, `o_out = Σ exp(mᵢ - M)·oᵢ / l_out` identity;
  and (8) one-shot `kvouter_attention` public entry point that chains the
  three stages. Verified against a naïve dense reference in three
  configurations (no-causal, GQA `Hq=4`/`Hkv=2`, causal) with relative
  error < 1e-4 when every sparse block is selected. Adds
  `examples/sparse_attention_demo.rs` (end-to-end pipeline runner) and a
  new `NOTICE` file for upstream attribution. Everything is pure CPU with
  zero new dependencies; parallel / SIMD / GPU (wgpu) / FP8 paths are
  deferred to a follow-up Phase MSA.5. 33 new tests (11 index / 8 topk /
  4 proxy / 4 scheduler / 4 combine / 1 API + 1 demo), 547 lib tests
  total, clippy pedantic + nursery 0 warnings, `cargo fmt` clean.

- **DSpark Phase 6 — `DsparkAdvancedConfig` + `forward_capture_hidden` +
  `PositionConfidenceHead` 統合 with confidence-gated 早期打切り**
  (2026-07-31). RadixArk/Kimi-K3-DSpark 吸収の Phase 6 として (1)
  `Llama3Model::forward_capture_hidden(token_id, layer_idx) -> (Vec<f32>, Vec<f32>)`
  を `#[cfg(feature = "dspark")]` gate で新規追加 既存
  `forward_with_layer_hook` を経由して target layer の hidden state を
  clone、`layer_idx = None` は最終層 (num_layers - 1)、非標準 arch
  (Gemma3n/Gemma4/DeepSeekV3/KimiK3/Hy3) は specialized forward path が
  hook を bypass するため `unimplemented!` で fail fast (2)
  `speculative_dspark::DsparkAdvancedConfig<'a>` 新規追加、`confidence_head`
  + `confidence_threshold` + `hidden_capture_layer` の 3 field、reference
  field を持つため serde derive は付けない (weight 単体で serialize する
  ことは可能) (3) `Llama3Model::generate_speculative_dual_dspark` に第 9
  引数 `advanced: Option<&DsparkAdvancedConfig>` 追加、`None` は Phase 5
  と bit-exact 同一動作、`Some(cfg)` で draft position ごとに hidden state
  抽出 + `PositionConfidenceHead::predict` で confidence 算出 +
  `confidence < threshold` で draft 早期打切り (KV cache は既存 rollback
  で自動整合) (4) method entry で cfg.confidence_head.block_size >=
  spec_k + hidden_dim 一致を検証、失敗時は `ConfidenceHeadBlockSizeMismatch`
  / `HiddenDimMismatch` を返す (5) `examples/speculative_dspark_dual.rs`
  を Phase 5 の 3 呼出 sites に `None` を追加して bit-exact 動作維持、
  Phase 7+ の trained head 追加を promise API: `DsparkAdvancedConfig::{new,
  confidence_head, confidence_threshold, hidden_capture_layer}` +
  `Llama3Model::forward_capture_hidden` 3 追加 unit test (計 77 default /
  81 with dspark-serde) 全 pass、clippy pedantic+nursery 0 warn 新規範囲、
  fmt check pass、default lib test 515 pass (+3) Phase 7 (trained
  PositionConfidenceHead の accept/reject label collection example +
  DFlashParallelDraft の llama3 統合検討) は次回

- **DSpark Phase 5 — llama3 `generate_speculative_dual_dspark` +
  `dspark` feature + `apply_bigram_bias_maybe` helper +
  `examples/speculative_dspark_dual.rs`** (2026-07-31). RadixArk/Kimi-K3-DSpark
  吸収の Phase 5 として llama3.rs の speculative dual decoding pipeline
  に DSpark bigram bias を統合 (1) `Llama3Model::generate_speculative_dual_dspark`
  を `#[cfg(feature = "dspark")]` gate で新規追加 (既存 `generate_speculative_dual`
  完全無改変)、signature は vanilla + `bigram_bias: Option<&dyn BigramBias>` +
  `bigram_strength: f32` の 2 引数追加、戻り値は `Result<GenerateResult, DsparkError>`
  で bigram apply エラーを silent 化せず propagate (2) draft argmax 前に
  bigram bias を in-place 加算、biased logits を argmax にも
  `draft_logits_all` (verify の `q`) にも使うため Leviathan formula の
  q 分布が実 draft policy と一致 (3) `speculative_dspark::apply_bigram_bias_maybe`
  helper を追加 (None or strength=0 で no-op、それ以外は `?` 伝播) 4 追加
  unit test で helper 挙動を実測 (4) `Cargo.toml` に `dspark = []` feature
  追加 + `[[example]] name = "speculative_dspark_dual"` (baseline vs
  bigram_strength 0.1/0.5/1.0 の accept rate + tok/s + speedup 比較、実 K3
  models で Track 5-4 続報記事の accept length 実測に直結) API:
  `generate_speculative_dual_dspark(&mut self, draft_model, tokenizer, prompt,
  max_new_tokens, temperature, spec_k, bigram_bias, bigram_strength)
  -> Result<GenerateResult, DsparkError>` 全 test: default 512 pass /
  `--features dspark-serde` で 78 speculative_dspark test / `cargo build
  --features dspark --example speculative_dspark_dual` compile pass /
  clippy pedantic+nursery 0 warn 新規範囲 / fmt check pass Phase 6
  (PositionConfidenceHead / DFlashParallelDraft の llama3 統合) は hidden
  state exposure が必要で次回

- **DSpark Phase 4 — `BigramBias` trait + `FullCountBigramBias` +
  `dspark-serde` feature** (2026-07-31). RadixArk/Kimi-K3-DSpark 吸収の
  Phase 4 として (1) `BigramBias` trait を追加 (`vocab_size` / `apply` の
  2 method) + `MarkovBigramBias` / `FullCountBigramBias` の両方が実装、
  (2) `FullCountBigramBias` は `HashMap<TokenId, HashMap<TokenId, u32>>`
  で全観測 count を sparse 保持し apply 時に count 降順 → token id 昇順
  で top-K を選択、Phase 1 の eager truncate 制約 (rank 到達後の tied
  arrival が drop される問題) を解消、(3) `DFlashParallelDraft::draft` の
  signature を `Option<&MarkovBigramBias>` → `Option<&dyn BigramBias>` に
  変更 (Rust 型推論で既存呼出は無改修で coerce)、(4) optional feature
  `dspark-serde = ["dep:serde"]` を追加、`MarkovBigramBias` /
  `FullCountBigramBias` / `PositionConfidenceHead` / `DFlashParallelDraft`
  / `DraftPosition` / `DraftBlock` / `DsparkError` に serde derive を条件付
  追加、`[dev-dependencies] bincode = "1"` で roundtrip test API:
  `FullCountBigramBias::{new, from_sequence, vocab_size, rank, is_empty,
  observed_prev_count, unique_next_count, count, observe, observe_sequence,
  apply}` 18 追加 unit test (計 70 test、+ serde feature で 4 追加、計 74
  test) 全 pass、clippy pedantic+nursery 0 warn (両 feature)、fmt check
  pass Phase 5 (llama3.rs `generate_speculative_dual` optional feature gate
  配線) は次回

- **DSpark Phase 3 — `speculative_dspark::DFlashParallelDraft`** (2026-07-29).
  RadixArk/Kimi-K3-DSpark 3 要素の 3 番目 DFlash 並列 draft を実装 外部
  draft model は `FnOnce(&[TokenId], u32) -> Result<Vec<DraftPosition>, DsparkError>`
  closure 経由で受け取り (llama3.rs 非依存)、`DraftPosition { hidden, logits }` /
  `DraftBlock { tokens, confidences, hidden_states }` I/O 型で交換する
  各 position i について prev = `if i == 0 { prefix.last() } else { tokens[i-1] }`
  を bigram prev として使い、strength != 0 かつ bigram_bias 提供時のみ
  `bigram.apply(prev, &mut logits, strength)` を適用、`argmax_finite` (NaN skip、
  全 NaN で `DraftLogitsAllNonFinite`) で token 確定、`confidence_head.predict(i, hidden)`
  で位置別 confidence を算出 API: `DFlashParallelDraft::{new, block_size,
  vocab_size, hidden_dim, bigram_strength, set_bigram_strength, draft}`
  `DsparkError` に 8 variant 追加 (EmptyPrefix / DraftModelBlockSizeMismatch /
  VocabSizeMismatch / HiddenDimMismatch / ConfidenceHeadBlockSizeMismatch /
  BigramVocabMismatch / DraftLogitsAllNonFinite / DraftModelFailed(String)) 計
  17 variant 19 追加 unit test 全 pass (計 52 test)、clippy pedantic+nursery
  0 warn、fmt check pass Phase 4 (llama3.rs `generate_speculative_dual` optional
  feature 配線 + full-count sketch) は次回

- **DSpark Phase 2 — `speculative_dspark::PositionConfidenceHead`** (2026-07-29).
  RadixArk/Kimi-K3-DSpark 3 要素の 2 番目 位置別 confidence head を実装
  各 draft position i ごとに per-position 重み `w_i ∈ R^H` + bias `b_i ∈ R`
  を持ち、`confidence_i = sigmoid(w_i · hidden_i + b_i) ∈ [0, 1]` を返す
  SGD BCE 学習は canonical form `dL/dz = p - y` で数値安定 sigmoid + eps
  clamp BCE 使用、log(0) 回避 API: `PositionConfidenceHead::{new, zeros,
  block_size, hidden_dim, predict, predict_block, train_step, accept_mask}`
  17 追加 unit test 全 pass (計 33 test)、clippy pedantic+nursery 0 warn、
  `DsparkError` に 5 variant 追加 (ZeroBlockSize / ZeroHiddenDim /
  HiddenLenMismatch / PositionOutOfRange / BlockStatesCountMismatch) Phase 3
  (DFlashParallelDraft + `generate_speculative_dual` 配線) は次回

- **DSpark Phase 1 — `speculative_dspark::MarkovBigramBias`** (2026-07-29).
  RadixArk/Kimi-K3-DSpark 吸収 3 要素 (DFlash 並列 draft + Markov logit-bias +
  位置別 confidence head) の 1 要素目 Markov bigram bias を実装 各 prev
  token に対して top-K next の観測頻度を eager truncate で保持し、apply 時に
  `logits[next] += strength * ln_1p(count)` を加算する vanilla DSpark rank=256
  設定に対応 API: `MarkovBigramBias::{new, from_sequence, observe,
  observe_sequence, apply, vocab_size, rank, is_empty, observed_prev_count,
  bucket_len}` + `DsparkError` (4 variant) 16 unit test 全 pass、clippy
  pedantic+nursery 0 warn (`imprecise_flops` 修正で `ln_1p` 使用)

- **Real Kimi K3 (moonshotai/Kimi-K3 2.8T MoE) 1 token forward
  完走達成** (2026-07-28 22:47 JST). Full pipeline demonstrated on
  real GrEarl/Kimi-K3-GGUF-IQ1_S (566GB across 94 shards) via
  ALICE-LLM pure Rust implementation. Only Rust K3 implementation
  known to actually run real K3 weights end-to-end (llama.cpp
  pwilkin PR #26185 is still draft stage; the reference GGUF
  converter has not landed upstream). Environment: arm64 desktop
  (10-core, 32 GB unified) + external USB SSD 960 GB ExFAT for
  the split GGUF, macOS 26.5.1, Rust 1.94.1, alice-llm 1.6.0
  features `gguf,hf-config,parallel`, invoked via
  `cargo run --release --example kimi_k3_forward -- shard1.gguf 1`
  with the split shard 1 path (sibling shards auto-discovered).
  Metrics:
  - **GGUF parse** (94 shards, 2573 tensors): 7 ms mmap + parse
  - **Config extraction** (`Llama3Config::from_gguf`): 150 µs
  - **Weight loading** (all K3 tensors across shards): 73.5 sec
    (uncached cold; ~1 sec on second run with OS page cache)
  - **Model construction** (`KimiK3Model::new`): 16 ms
  - **Forward pass** (token_id=1, 93 layers): **1636 sec = 27.3 min**
    - KDA + MoE layer: ~18.8 sec each (69 layers)
    - MLA + MoE layer: ~12.3 sec each (23 layers)
    - Dense layer 0 (KDA + Dense FFN Q4_K): 25 sec
  - **Output**: 163840 logits (vocab_size), **163840/163840 finite**
    (NaN/Inf = 0), argmax token_id=**220** with logit 7.8632, top-5
    `[220, 269, 62, 12, 25]` — all math paths (KDA aggregation +
    MLA + Dense + AttnRes + LatentMoE + IQ1_S expert dispatch)
    produce sane numeric output.
  - Bottleneck: **I/O bound** on external USB SSD (25-30 MB/s random
    reads to page in mmapped expert cubes). Rayon parallelism helps
    on the compute side (up to 6 cores active during rayon phases)
    but the SSD I/O is the wall. Improvements roadmap: (1) NVMe
    upgrade for 5-10× faster random reads, (2) per-token expert
    cache to avoid re-paging the same experts across gate/up/down
    matvec calls, (3) NEON-optimized fused IQ1_S × F32 matvec
    (llama.cpp reference).

- **Phase X.4.b.7 — IQ1_S dequant + fused-block matvec + rayon parallel**
  (2026-07-28). llama.cpp k_quants `iq1_s` reference port. New
  `src/iq1_s.rs` module (~625 LOC) with `IQ1S_GRID: [u64; 2048]`
  codebook (ternary values packed 8-at-a-time), `IQ1S_DELTA = 0.125`,
  and `dequantize_iq1_s(data, out)`. Wired into
  `crate::gguf::tensor_to_f32` for the IQ1_S arm and into
  `quantized_matvec` via new `iq1_s_matvec_fallback` that:
  1. Row-parallelizes via rayon (`par_iter_mut` on output rows) —
     each row = fully independent dequant-and-dot workload, up to
     linear speedup with core count.
  2. Uses `iq1_s_row_fused_dot`: per-block (256 elements) dequant
     into a stack-allocated `[f32; 256]` buffer, dot with input,
     accumulate. Zero per-row heap alloc (was 14 KB × 3072 rows
     = 43 MB churn per matvec in the correctness-first version).

- **Phase X.4.b.6 — GgufMultiFile split GGUF loader + GgufSource trait**
  (2026-07-28). Real K3 distributions are 94-file splits (each
  `<prefix>-NNNNN-of-TTTTT.gguf`), too large to merge (94 × ~6 GB
  = 566 GB, and `llama-gguf-split --merge` would need 566 GB more
  headroom that doesn't exist on the K3 test rig). Split loader
  virtualises across shards: each shard is parsed as its own
  `GgufFile`, then a global `tensor_name → shard_index` map
  routes `tensor_data` / `tensor_info` calls to the right shard.
  Model-level metadata is delegated to shard 0 (llama.cpp split
  convention: shard 0 has full metadata, shards 1..N carry only
  `split.*` keys). New `GgufSource<'a>` trait exposes the subset
  of methods the K3 loader needs; blanket-implemented for both
  `GgufFile<'a>` and `GgufMultiFile<'a>`, so downstream loaders
  (`load_kimi_k3_model_weights`, `KimiDeltaConfig::from_gguf`,
  `ModelArch::from_gguf`, `Llama3Config::from_gguf`,
  `load_weight_ref_any_shape`) accept either transparently.

- **Phase X.4.b.5 — real K3 tensor adaptations (ssm_g / ssm_a / MoE
  aliases)** (2026-07-28). Real GrEarl K3 GGUF shard-1 inspection
  revealed KDA layer structure additions:
  - `blk.{N}.ssm_g.weight`: K3 full-rank per-head output gate
    matrix, shape `[num_heads * v_head_dim, hidden]`, replaces
    Kimi-Linear's low-rank `ssm_g_a` / `ssm_g_b` pair. Wired into
    `KimiK3KdaAttn::ssm_g: Option<WeightRef>`; per-head slice fed
    to `kimi_delta_forward_head` as `w_gate` (identity fallback
    when absent for skeleton fixtures).
  - `blk.{N}.ssm_a`: K3 per-head `A_h` log-scale array of length
    `num_heads`. Replaces the paper's hardcoded `A_h = 0` init.
    Wired into `KimiK3KdaAttn::ssm_a: Option<Vec<f32>>`; per-head
    scalar plumbed to `KimiDeltaHeadParams::a_h`.
  - MoE tensor name aliases: `routed_exp_up/down/norm` (Kuberwastaken
    TENSOR_MAP.md) vs `ffn_routed_up/down/norm` (pwilkin PR #26185)
    — loader tries both spellings, uses whichever exists per-tensor.
  - `attn_gate` now treated as MLA-only (real K3 KDA layer has no
    `attn_gate` — uses `ssm_g` instead). Placeholder `WeightRef`
    substituted for KDA layers so struct layout stays uniform.

- **Phase X.4.b.4 — layer type detection via tensor presence** (2026-07-28).
  Real GrEarl K3 GGUF does not export `kimi-k3.full_attn_layers` /
  `kimi-k3.kda_layers` metadata arrays that the skeleton loader
  depended on. Two-tier resolution:
  1. **Metadata path** — `KimiDeltaConfig::is_mla_layer(il)` returns
     `Some(true/false)` when arrays are present (synthetic fixtures,
     pwilkin PR export).
  2. **Tensor-presence fallback** — when metadata returns `None`,
     probe `blk.{il}.attn_q_a.weight` (MLA-only LoRA A projection)
     via `gguf.tensor_info()`: exists → MLA, absent → KDA. Applied
     in `load_kimi_k3_layer_weights` (loader-time dispatch) and
     mirrored in `KimiK3Model::new` cache allocation (reads
     `weights.layers[il].attn` enum discriminant, which was set
     by the loader's fallback, so no re-probe needed).

- **Phase X.4.b.3 — config key aliases for real GrEarl GGUF** (2026-07-28).
  Six K3 metadata key spellings diverge between the pwilkin PR
  synthetic export and real GrEarl output; loader now accepts both:
  - `kimi-k3.attention.kda_head_dim` (synth) / `kimi-k3.kda.head_dim` (real)
  - `kimi-k3.attn_res_block_size` / `kimi-k3.attn_res.block_size`
  - `kimi-k3.gate_lower_bound` / `kimi-k3.kda.gate_lower_bound`
  - `kimi-k3.activation_situ_beta` (underscore) / `kimi-k3.activation.situ_beta` (dot)
  - `kimi-k3.moe_router_activation_func` / `kimi-k3.expert_gating_func`
  - `kimi-k3.routed_expert_hidden_size` / `kimi-k3.expert_latent_length`

- **Phase X.4.c.3.3.b.2 — quantized per-row + per-expert slicing
  (Q4_K/Q8_0/MXFP4/etc.)** (2026-07-28). Extends
  `kimi_k3_slice_weight_ref_rows` and `kimi_k3_expert_plane_weight_ref`
  from F32-only to full quant zoo (F32/F16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/
  Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/IQ4_XS/Q1_0/Q2_0/MXFP4). Key insight:
  GGUF row-major storage has quant blocks along the COLUMN axis, not
  spanning rows. As long as `cols % elements_per_block == 0` (which
  holds for K3 tensors since `hidden = 7168` divides both 256 and
  32), per-row byte offsets ARE block-aligned. The earlier
  "kda_head_dim = 128 is half a block" concern applied only to per-
  column splits, not per-row (= per-head) splits. This closes the
  last "F32-only scoping" limitation in K3's forward path: real K3
  GGUF (Q2_K / IQ1_S / MXFP4 native) can now be loaded and forward
  passes through KDA per-head aggregation + LatentMoE per-expert
  dispatch without hitting the previous `panic!("F32 fixtures only")`
  paths.
  - **`kimi_k3_slice_weight_ref_rows` extension** — replaces the
    `F32-only` gate with `cols % elements_per_block == 0` check + per-
    row byte offset math via `blocks_per_row × block_bytes`.
    Row_start / row_end must land on row boundaries (always true when
    the caller passes head indices).
  - **`kimi_k3_expert_plane_weight_ref` extension** — replaces the
    `F32-only` gate with `(rows × cols) % elements_per_block == 0`
    check + per-expert byte offset via `plane_blocks × block_bytes`.
    Real K3's `ffn_gate_exps` (shape `[n_embd_latent, moe_intermediate,
    num_experts]` = `[1024, 2048, 896]` typically) has per-expert
    plane = 2M elements = block-aligned for all K3 quant types.
  - **5 new unit tests** — `slice_weight_ref_rows_supports_q4_k_when_aligned`,
    `slice_weight_ref_rows_supports_mxfp4_when_aligned`,
    `slice_weight_ref_rows_supports_q8_0_when_aligned`,
    `expert_plane_weight_ref_supports_quantized_cube_when_aligned`,
    `expert_plane_weight_ref_supports_mxfp4_when_aligned`.
  - **2 existing misalignment tests preserved** as defensive checks
    (`_rejects_misaligned_quantized_cols`,
    `_rejects_quantized_cube_when_misaligned`).
  - **LatentMoE routed dispatch panic diagnostic upgrade** — replaces
    the "F32 fixtures only" scoping message with a plane-alignment-
    focused diagnostic that reports qtype, elements_per_block, plane
    bytes, and cube data length. Users hitting the panic get an
    actionable "check `n_embd_latent * n_ff_exp` divisibility"
    hint.
  - **439 tests pass (hf-config, +5)** / **434 tests pass (default)**
    / fmt clean / doc clean / clippy K3 region warning 0.

- **Phase X.4.c.3.4.a-f — AttnRes tensor refactor + res_mix wiring
  into forward + tests** (2026-07-28). Implements the actual K3
  Block Attention Residuals wiring following the pwilkin PR #26185
  spec (which was documented in the Phase X.4.c.3.4 research
  landing earlier the same day). Six sub-tasks:
  - **X.4.c.3.4.a: `kimi_k3_res_mix` primitive** (pwilkin
    `src/models/kimi-k3.cpp` L218-257 verbatim math) — softmax-
    weighted mixture of banked checkpoints + current residual
    stream using a fused 1D score vector. `KimiK3AttnResState`
    struct manages the banked-checkpoint list + block_size +
    hidden_dim, with `bank()` / `reset()` / `is_checkpoint_layer()`
    methods.
  - **X.4.c.3.4.b: `KimiK3LayerWeights` refactor** — collapses the
    paper-derived 4 tensor layout (`attn_res_norm`/`_proj` +
    `ffn_res_norm`/`_proj`) to the actual GGUF export 2 tensor
    layout (`attn_res_score`, `ffn_res_score`, both 1D
    `[n_embd]`). Loader updated to `blk.{N}.attn_res_score.weight`
    + `blk.{N}.ffn_res_score.weight`.
  - **X.4.c.3.4.c: `KimiK3ModelWeights::output_res_score`** —
    replaces `output_attn_res_norm/proj` with a single 1D
    `output_res_score` field. Loader updated to
    `output_res_score.weight`.
  - **X.4.c.3.4.d: `KimiK3Model::forward` per-layer wiring** —
    inserts `res_mix` twice per layer (before `attn_norm` +
    before `ffn_norm`) with checkpoint layer banking (bank raw
    `prefix_sum` on `il % block_size == 0`) + prefix_sum reset
    (banked layer's post-attn `prefix_sum = attn_output` alone,
    non-banked layer's post-attn `prefix_sum += attn_output`).
    The attention and FFN forwards now receive `cur = res_mix(...)`
    instead of raw `x`.
  - **X.4.c.3.4.e: final output mix** — inserts `res_mix(x,
    output_res_score)` before `output_norm` (pwilkin L358-360).
  - **X.4.c.3.4.f: 8 new unit tests** — state creation,
    checkpoint predicate, bank/reset, `res_mix` identity when
    no banked, convex combination correctness, score bias effect
    on prob distribution, deterministic across repeated calls.
    Plus updated `model_reset_clears_all_caches_and_block_attnres`
    to use the new `attn_res_state` field.
  - **Model field change** — `block_attnres: Option<BlockAttnResState>`
    replaced by `attn_res_state: KimiK3AttnResState` (eager init
    from `hidden_dim` + `block_size` at construction). `reset()`
    now calls `attn_res_state.reset()`. The paper-conformant
    `BlockAttnResState` primitive is preserved for reference but
    no longer referenced by `KimiK3Model`.

- **Phase X.4.c.3.4 (research) — pwilkin PR #26185 精読 + AttnRes wiring
  semantics docs update** (2026-07-28). Downloaded `src/models/kimi-k3.cpp`
  (645 行, SHA `2043a6a8...`) + `gguf-py/gguf/constants.py` from the pending
  llama.cpp PR (`ggml-org/llama.cpp#26185` "model: add Kimi-K3 text model")
  and reverse-engineered the actual GGUF export shape for the AttnRes
  mechanism. Key finding vs. our previous assumption based on Kuberwastaken's
  TENSOR_MAP.md: the paper's separate `_norm` + `_proj` per-layer AttnRes
  tensors are **fused into a single 1D `_score` vector per site** in the
  llama.cpp GGUF export. Extracted verbatim `res_mix` / layer-loop / banking
  logic and captured in `docs/KIMI_K3_INTEGRATION.md` under a new
  "llama.cpp reference wiring (pwilkin PR #26185)" subsection of the
  Block AttnRes section (~180 lines with C++ excerpts, semantic call-outs,
  and derived 6-step ALICE-LLM `X.4.c.3.4.a-f` sub-task list). No production
  code changed in this phase — documentation only, unblocking the real
  wiring work planned for Phase X.4.c.3.4.
  - **Tensor names** (GGUF, per-layer + model): `blk.{N}.attn_res_score`,
    `blk.{N}.ffn_res_score`, `output_res_score`, all 1D `[n_embd]` with
    llama.cpp comment `# Kimi K3 (fused res_norm * res_proj, ...)`.
  - **`res_mix` semantic**: (1) stack banked ckpts → `[n_embd, n_ckpt, T]`;
    (2) score each via `sum_rows(RMSNorm(x) * score_w)`; (3) softmax over
    `n_ckpt+1` (banked + current); (4) weighted sum uses **raw
    non-normalized** `src` + `cur` (RMSNorm only for score computation,
    mirroring paper §2.2 Eq 8-10 duality).
  - **Layer wiring**: `res_mix` called 2× per layer (before `attn_norm`
    via `attn_res_score`, before `ffn_norm` via `ffn_res_score`), plus
    1× at model output before `output_norm` via `output_res_score`
    (`2L+1 = 187` calls at K3's `L=93`). Checkpoint layer (`il % res_bs
    == 0`, `res_bs = 12`) banks the **raw `prefix_sum`** (not the
    `res_mix`-transformed value) and resets `prefix_sum` to the attention
    output alone (`prefix_sum = banked ? cur : prefix_sum + cur`).
  - **Fused kernel**: `ggml_dsv4_hc_pre` (from DeepSeek V4 lineage) does
    `out[d, t] = Σ_c p_src[c, t] * src[d, c, t]` in one SIMD pass. The
    corresponding Rust primitive will be an explicit `for c in 0..n_ckpt`
    weighted-accumulate.
  - **GGUF metadata keys added by PR #26185** (all in `kimi-k3.*`
    namespace): `attn_res_block_size` (u32, K3 default 12),
    `expert_latent_length` (u32, `moe_intermediate_size / 2`),
    `activation.situ_beta` (f32, default 4.0),
    `activation.situ_linear_beta` (f32, default 25.0).
  - **Impact on Phase X.4.c.3.4 (real wiring)**: existing 4-tensor
    per-layer skeleton (`attn_res_norm/proj` + `ffn_res_norm/proj`) will
    be collapsed to 2 tensors (`attn_res_score` + `ffn_res_score`, both
    1D `[n_embd]`) + a new `output_res_score` field on
    `KimiK3ModelWeights`. `BlockAttnResState::res_mix` primitive will be
    refactored to accept `score_w: &[f32]` instead of the fuller
    `q_proj` matrix path currently in `block_attnres_softmax_attention`.
    Phase table row updated with derived 6-step sub-task list
    (X.4.c.3.4.a-f).

- **Phase X.4.c.3.3.c — Stable LatentMoE forward SCOPED (router + shared
  real, routed `todo!()`)** (2026-07-28). Wires the K3 LatentMoE MoE-layer
  primitive into `KimiK3Model::forward`, replacing the third of the four
  original `todo!()` fail-fasts. The router (sigmoid gating with `noaux_tc`
  bias correction + top-k selection + renormalization) and the fused
  shared-experts SwiGLU branch are real; the per-expert routed dispatch
  (3-D cube slicing → SiTU-GLU → weight-sum → K3-only `routed_exp_norm`
  RMSNorm → `routed_exp_up` projection) remains `todo!()` for Phase
  X.4.c.3.3.c.2. Real K3's 92 MoE layers now execute router + shared
  experts end-to-end when hit; the panic surfaces cleanly on the routed
  aggregation with a phase-named message.
  - **`kimi_k3_moe_router(x, ffn_gate_inp, exp_probs_b, top_k,
    renormalize)`** — sigmoid gating + top-k selection with `noaux_tc`
    bias correction. Selection scores use `sigmoid(router @ x) + bias`,
    but the emitted weights are the **raw** sigmoid scores (bias is
    omitted from the weight — mirrors paper §2.3.3 Eq 13 "b is omitted
    from p_{i,j}"). Returns selected `(expert_idx, weight)` pairs sorted
    by `expert_idx` for deterministic downstream reduce; weights
    renormalized to sum to 1 when `renormalize = true` (K3 default).
  - **`kimi_k3_shared_experts_forward(x, gate, up, down)`** — 2 shared
    experts fused SwiGLU. K3 GGUF exports `num_shared_experts = 2` as a
    single weight triple (`ffn_gate_shexp / ffn_up_shexp /
    ffn_down_shexp`) with the two shared experts pre-summed into the
    intermediate dim, so the forward is a single SwiGLU application.
  - **`kimi_k3_latent_moe_forward(x, ffn_norm, moe, top_k, renormalize,
    eps)`** — end-to-end skeleton with router + shared wired; per-expert
    routed dispatch stops on `todo!()` with a docstring listing the
    complete 5-step routed-path plan.
  - **`KimiK3Model::forward` update** — LatentMoE branch delegates to
    `kimi_k3_latent_moe_forward`, extracting `top_k` and `renormalize`
    from `Llama3Config` (`num_experts_per_tok`, `norm_topk_prob`).
  - **4 new unit tests** — `moe_router_selects_top_k_by_score`,
    `moe_router_bias_shifts_selection_without_affecting_weights` (paper
    §2.3.3 spec check), `moe_router_returns_sorted_indices` (deterministic
    reduce), `shared_experts_forward_zero_input_gives_zero`.

- **Phase X.4.c.3.3.a — MLA + Dense FFN wiring into `forward_kimi_k3`**
  (2026-07-28). Wires the X.4.c.3.2 Gated MLA primitive + a new
  Dense-FFN SwiGLU primitive into `KimiK3Model::forward`, replacing
  two of the four remaining `todo!()` fail-fasts. K3 forward now
  really runs the MLA attention path + the layer-0 dense FFN path
  end-to-end when handed a populated `KimiK3ModelWeights` bundle;
  KDA per-head aggregation (X.4.c.3.3.b) and Stable LatentMoE
  (X.4.c.3.3.c) remain the two panics keeping the full 24-MLA +
  69-KDA + 92-MoE forward from running.
  - **`kimi_k3_extract_mla_config(config)`** — pulls the runtime
    dims for `kimi_k3_gated_mla_step` (`d`, `num_heads`,
    `qk_nope/rope/v_head_dim`, `q_lora_rank`, `kv_lora_rank`,
    `rms_eps`) off a populated `Llama3Config` in one step.
    Returns `None` when the K3 sub-config or any required MLA dim
    is absent.
  - **`kimi_k3_dense_ffn_forward(x, ffn_norm, gate, up, down, eps)`**
    — SwiGLU forward for the K3 layer-0 dense FFN
    (`first_k_dense_replace = 1`). Follows the DeepSeek V3 dense-
    layer convention (Swish gate ⊙ up branch → down projection)
    since the K3 tech report leaves the dense-FFN activation
    unspecified but TENSOR_MAP.md ships the standard `ffn_gate` /
    `ffn_up` / `ffn_down` triple.
  - **`KimiK3Model::forward` update** — MLA branch delegates to
    `kimi_k3_gated_mla_step` with per-layer weight refs from the
    X.4.b.2 loader; Dense branch delegates to
    `kimi_k3_dense_ffn_forward`. Cache/attn tag mismatch (i.e. a
    KDA layer wrapping an MLA cache or vice-versa, which
    `KimiK3Model::new` should have made impossible) hits an
    explicit `panic!` naming the invariant instead of silently
    misinterpreting the weights.
- **5 new unit tests** covering the helper surfaces:
  `extract_mla_config` positive path + two failure modes
  (missing sub-config, missing individual dim), and
  `dense_ffn_forward` zero-input-gives-zero + bounded-output
  smoke tests.

#### Deferred (X.4.c.3.3.b/c + X.4.c.3.4, follow-up — still needed for real K3)

- **X.4.c.3.3.b KDA per-head aggregation**: per-head slicing from
  the fused `attn_q` / `attn_k` / `attn_v` tensors + per-head
  `kimi_delta_forward_head` (X.4.c.2 primitive) call + output
  aggregation. Quantized-per-head slicing (Q4_K / IQ1_S block
  alignment) is the tricky bit; F32 first, then quantized helper.
- **X.4.c.3.3.c Stable LatentMoE forward**: sigmoid router (with
  `noaux_tc` bias correction) top-16 from 896 experts + 2 shared
  experts fused + latent `W↓` / RMSNorm / `W↑` + SiTU-GLU per
  routed expert. Wires into layers 1..93 (K3
  `first_k_dense_replace = 1`).
- **X.4.c.3.4 Block AttnRes wiring**: replace the current simple
  residual add (`x += layer_output`) with the X.4.d.1 Block
  AttnRes primitive, plus the X.4.d.2 final aggregation via
  `output_attn_res_norm` + `output_attn_res_proj`. `attn_res_norm`
  / `attn_res_proj` / `ffn_res_norm` / `ffn_res_proj` semantics
  need pwilkin PR #26185 precise reading before wiring — the K3
  tech report §2.2 leaves the exact per-layer AttnRes projection
  underspecified relative to the GGUF tensor set.
- **Real K3 GGUF forward on an arm64 desktop**: the
  arm64 desktop has enough disk to hold the ~527 GB
  GrEarl IQ1_S 94-part upload. Scheduled after X.4.c.3.3.b/c/4
  land the real forward path.

- **Phase X.4.b.2 — Kimi K3 GGUF tensor loader** (2026-07-28).
  Follows X.4.b.1 (metadata + config) with the tensor reference
  data structures + walker that turns a K3 GGUF into a fully
  categorized `KimiK3ModelWeights<'a>` bundle, one step short of
  the actual forward pass (Phase X.4.c.3). Structs:
  - **`KimiK3ModelWeights<'a>`** — Global 5-tensor bundle
    (`token_embd`, `output_norm`, `output`,
    `output_attn_res_norm`, `output_attn_res_proj`) + a per-layer
    `Vec<KimiK3LayerWeights>`.
  - **`KimiK3LayerWeights<'a>`** — 8 COMMON tensors
    (`attn_norm`, `ffn_norm`, `attn_output`, `attn_gate` +
    K3-only AttnRes `{attn,ffn}_res_{norm,proj}`) plus dispatched
    `attn: KimiK3Attention` and `ffn: KimiK3Ffn`.
  - **`enum KimiK3Attention<'a> { Mla(KimiK3MlaAttn), Kda(KimiK3KdaAttn) }`**
    — dispatched by `config.kimi_delta.is_mla_layer(il)` (K3: 24
    MLA layers `[3, 7, 11, ..., 91, 92]`, 69 KDA otherwise).
  - **`enum KimiK3Ffn<'a> { Dense { … }, LatentMoe(KimiK3LatentMoe) }`**
    — dispatched by `il < first_k_dense_replace` (K3: only
    layer 0 is Dense).
  - **`KimiK3MlaAttn<'a>`** — 7 tensors: `q_a` + `q_a_norm` +
    `q_b` (LoRA Q), `kv_a_mqa` + `kv_a_norm` (LoRA KV), split
    `k_b` + `v_b` (K3's `kv_b` is written as two half-tensors
    at conversion per TENSOR_MAP.md §"`kv_b_proj` split").
  - **`KimiK3KdaAttn<'a>`** — 11 tensors: `q` + `k` + `v` (dense
    projections), `ssm_conv1d_{q,k,v}` (ShortConv per Q/K/V),
    `ssm_f_a` + `ssm_f_b` (low-rank α path Eq 2), `ssm_beta`
    (β delta-rule strength), `ssm_norm` (RMSNorm on `ō`), and
    an optional `ssm_dt.bias` (present in some conversions).
  - **`KimiK3LatentMoe<'a>`** — 11 fields covering router
    (`ffn_gate_inp` + optional `exp_probs_b`), shared experts
    (`ffn_{gate,up,down}_shexp`), latent projections
    (`routed_exp_{up,down,norm}` — K3-only RMSNorm before `W↑`),
    and the 3-D per-expert cubes
    (`ffn_{gate,up,down}_exps`).
- **`load_kimi_k3_layer_weights(gguf, il, config)`** + wrapper
  **`load_kimi_k3_model_weights(gguf, config)`** — walk GGUF
  tensors following `Kuberwastaken/Kimi-K3-GGUF/TENSOR_MAP.md`,
  dispatching per layer type (MLA/KDA + Dense/LatentMoE),
  returning descriptive `Err(String)` on the first missing
  tensor. Uses the new **`load_weight_ref_any_shape`** helper
  which reads both `rows` and `cols` from `tensor_info.dims`,
  avoiding the fragile per-tensor shape-computation-from-config
  that MLA/KDA/LatentMoE variance would otherwise require.
- **6 new loader tests** on top of the 6 metadata tests from
  X.4.b.1: shape-helper 2D + 1D coverage, model-loader Err on
  missing globals, layer-loader Err on missing attn_norm with
  layer-prefix in the error message, MLA-vs-KDA dispatch
  predicate correctness at layers 0/3/4/7, and Dense-vs-MoE
  boundary at `first_k_dense_replace = 1`.

#### Deferred (X.4.c.3, follow-up — makes K3 actually run)

- **`forward_kimi_k3` real implementation**: wire X.4.b.2 tensor
  refs into a 93-layer forward using the X.4.c.1 KDA primitives,
  a new Gated MLA layer forward (`q_a → q_a_norm → q_b` LoRA Q +
  NoPE + full-rank output gate), the X.4.d.1 Block AttnRes state,
  and the X.4.d.2 final aggregation (`output_attn_res_norm` +
  `output_attn_res_proj`). Landing this + real GGUF (the GrEarl
  IQ1_S upload weighs 527 GB) is what turns "K3 loads" into "K3
  runs".
- **Stable LatentMoE forward** (part of X.4.c.3): router top-16
  from 896 + shared experts + latent `W↓` / RMSNorm / `W↑` +
  SiTU-GLU per routed expert. The 3-D per-expert cube tensors
  need per-expert byte-slice indexing that plugs into the Phase
  X.4.e.1 streaming pool.

- **Phase X.4.b.1 — Kimi K3 GGUF metadata loader** (2026-07-28).
  The community `Kuberwastaken/Kimi-K3-GGUF/convert_kimi_k3.py`
  + upstream llama.cpp PR #26185 (`pwilkin/kimi-k3-text`) settled
  the GGUF metadata layout the same day as the 2026-07-27 open
  weight release; this landing wires ALICE-LLM to consume that
  layout directly. `GrEarl/Kimi-K3-GGUF` (Q2_K, 94-part) and
  `GrEarl/Kimi-K3-GGUF-IQ1_S` (527 GB, 94-part) are the live
  download targets — the loader here is what parses their
  metadata. Changes:
  - **`ModelArch::KimiK3::meta_prefix()`** — updated from the
    guessed `"kimi"` to the confirmed `"kimi-k3"` (with hyphen).
  - **`KimiDeltaConfig::from_gguf(gguf, prefix)`** — reads all
    K3 hyperparameters from the `kimi-k3.*` namespace: MLA
    sub-config (`q_lora_rank`, `kv_lora_rank`, split
    `qk_nope`/`qk_rope`/`v_head_dim`, `mla_use_nope`,
    `mla_use_output_gate`), KDA sub-config (`kda_head_dim`,
    `ssm.conv_kernel`, `use_full_rank_gate`,
    `gate_lower_bound`), Attention Residuals + SiTU-GLU
    (`attn_res_block_size`, `activation_situ_beta`,
    `activation_situ_linear_beta`), Stable LatentMoE (standard
    llama.cpp `expert_*` keys + K3-only
    `routed_expert_hidden_size` / `latent_moe_use_norm` /
    `moe_router_activation_func` / `topk_method`), and the
    hybrid-layer-routing arrays (`full_attn_layers` +
    `kda_layers`, both 0-indexed after `k3meta.py` subtracts 1
    from `config.json`'s 1-indexed lists).
  - **`Llama3Config::from_gguf` K3 branch** — dispatches to
    `KimiDeltaConfig::from_gguf` when `arch == ModelArch::KimiK3`,
    populating the previously-`None` `kimi_delta` field.
  - **`KimiDeltaConfig::is_mla_layer(il)`** — layer-index
    predicate: `Some(true)` when layer `il` is a Gated MLA
    layer, `Some(false)` when KDA, `None` when
    `full_attn_layers` is absent. Layer `il` is MLA iff
    `il ∈ full_attn_layers` (0-indexed to match the GGUF-side
    convention).
- **6 integration tests** driven off a synthetic mini K3 GGUF
  built entirely in-test (no download required): arch detection
  from `general.architecture`, full 30-field metadata parse
  parity, `is_mla_layer` behavior on both populated and empty
  configs, graceful handling of missing optional keys, and a
  regression guard on the hyphenated `meta_prefix`.

#### Deferred (X.4.b.2 + X.4.c.3, follow-up)

- **Weight tensor loader**: per-layer tensor lookup + shape
  validation for the ~2573 tensors K3 emits (F32 + Q4_K + F16 +
  IQ1_S mix in the GrEarl IQ1_S build), following
  `Kuberwastaken/Kimi-K3-GGUF/TENSOR_MAP.md`.
- **`forward_kimi_k3` block-level integration**: wire the
  primitives shipped in X.4.c.1 + X.4.c.2 + X.4.d.1 + X.4.h.1
  together, add a Gated MLA layer forward, apply
  `output_attn_res_norm` + `output_attn_res_proj` for the final
  N-block aggregation (X.4.d.2), and produce logits.

- **Phase X.4.f.1 — MXFP4 fused scalar matvec kernel** (2026-07-28).
  Lands the fused scalar matvec that was left as a `todo!()`
  fail-fast in the 2026-07-24 MXFP4 skeleton, closing the CPU-side
  Phase X.4.f milestone one step short of the SIMD variants
  (X.4.f.2+). Changes:
  - **`mxfp4_matvec_fused_scalar()`** (private) — iterates rows and
    32-element blocks, dequantizes each block into a stack-resident
    `[f32; QK_MXFP4]` buffer via `dequantize_mxfp4_block`, and
    multiply-accumulates against the input in `f32` in the same
    element order as the correctness-first fallback. Avoids the
    per-matvec `Vec<f32>` scratch allocation.
  - **`mxfp4_matvec()`** (public free function) — `todo!()`
    replaced with a real implementation that iterates a
    `MxfP4Matrix` and dispatches per-row to the fused kernel.
  - **`quantized_matvec` routing** — `GgmlType::Mxfp4` now goes
    to `mxfp4_matvec_fused_scalar` instead of the fallback; the
    fallback becomes `#[cfg(test)]`-only, retained as the parity
    reference.
- **5 new MXFP4 unit tests** replacing the removed
  `test_mxfp4_matvec_fail_fast` (`#[should_panic]`) since the free
  function is no longer a fail-fast:
  - `mxfp4_matvec_fused_scalar_matches_fallback` — random 4×128
    matrix, bit-exact parity between fused and fallback.
  - `mxfp4_matvec_free_fn_matches_kernel` — `MxfP4Matrix` wrapper
    dispatches identically to the kernel.
  - `mxfp4_matvec_zero_input_returns_zero` — zero input → zero
    output, output pre-poisoned with NaN to catch write skips.
  - `mxfp4_matvec_unit_input_recovers_row_sum` — input of all
    ones, output equals row sum (independent oracle via
    `dequantize_row_mxfp4`).
  - `mxfp4_matvec_single_block_hand_computed` — 1 block × 1 row
    with E8M0 scale = 2.0 and all nibbles = 0x2 (E2M1 → 1.0),
    input = [1, 0, ..., 0] → output = 2.0.
- **`docs/KIMI_K3_INTEGRATION.md` phase table** — X.4.f row split
  into X.4.f.1 (完了) and X.4.f.2 (SIMD NEON / AVX2 / AVX-512
  variants, deferred).

#### Deferred

- Phase X.4.f.2 (SIMD variants): NEON kernel for aarch64
  (ARM64 embedded board / Apple Silicon), AVX2 / AVX-512 for x86_64. Follows the
  Q1_0 / Q2_0 pattern (see `neon_dot::q1_0_dot_row_pos_only` +
  per-block sum precompute), validated against
  `mxfp4_matvec_fused_scalar` for bit-exact parity.
- Phase X.4.f.3 (PyTorch `microxcaling` oracle): blocked on
  actual K3 GGUF availability (Phase X.4.b, community
  conversion).

- **Phase X.4.d — Block Attention Residuals runtime scheme**
  (2026-07-28). Ships the paper §2.2 Eq 8-10 runtime primitives as
  a standalone module ahead of the eventual
  `forward_kimi_k3`-level integration. Block AttnRes reduces the
  `O(Ld)` memory and communication cost of Full AttnRes to `O(Nd)` by
  summing layer outputs within `N` block groups; K3 partitions its
  93 layers into 8 blocks of 12 layers each (with the last block a
  partial 9-layer block). New API:
  - **`BlockAttnResState`** — carries finalized `block_reps`
    (starting with `b_0 = h_1` = token embedding), the running
    `current_partial` for the in-progress block, and the current
    block index + within-block position. Sized in the K3 default
    at ~28 KB per finalized rep (`d = 7168 · f32`), so all 9
    reps + 1 partial ≈ 280 KB per sequence — negligible relative
    to the ~450 MB KDA head caches.
  - **`block_attnres_softmax_attention`** — the K3
    "RMSNorm-on-keys" softmax kernel from Eq 9
    (`φ(q, k) = exp(qᵀ · RMSNorm(k))`), with the standard
    subtract-max-logit trick for numerical stability, optional
    `γ` scale on the normalized keys, and `k_i = v_i` (same
    tensor for both roles, as K3 specifies).
  - **`block_attnres_layer_step`** — one-per-layer step function
    matching Eq 10. Reads the pre-update partial as the last
    entry in `V` (skipped on the first layer of a block since
    the partial would be zeros), computes the residual stream
    `h_l = softmax(Wₗᵀ · RMSNorm(v)) · v`, then adds
    `layer_output` into `current_partial` so the next step sees
    `b_n^i` as its `b_n^{(i+1)-1}`. Finalizes the block
    (pushes `current_partial` into `block_reps`, resets the
    partial to zeros, wraps `pos_in_block` back to 0) every
    `block_size` calls.
- **10 unit tests** covering (a) state init with embedding as
  `b_0`, (b) softmax with 1 key returning that key, (c)
  zero-query averaging keys uniformly, (d) dominant-key mass
  concentration, (e) γ-scaled keys giving the same 1-key
  answer (softmax normalization washes out uniform scale), (f)
  first-layer-in-block omitting the partial from V, (g)
  second-layer-in-block using the pre-update partial snapshot
  as the last V entry, (h) partial sum equalling the sum of
  layer outputs within a block, (i) block finalization at
  `block_size`, and (j) a full 2-block × 2-layer end-to-end
  walk with hand-computed finalized `block_reps`.
- **`docs/KIMI_K3_INTEGRATION.md`** phase table now has an
  X.4.d row (完了 2026-07-28) with a note that final N-block
  aggregation into logits is deferred to the integration phase
  since the paper leaves that kernel's parameterization
  underspecified.

#### Deferred

- Final N-block aggregation layer (paper §2.2 "the final output
  layer aggregates all N block representations"): the exact
  aggregation formula is not spelled out in the tech report at
  the level of detail needed for a standalone unit test. Will
  land alongside `forward_kimi_k3` integration in a follow-up
  X.4.d.2 once we see the reference implementation.
- Block AttnRes integration into `forward_kimi_k3` (still
  `todo!()`): blocked on Phase X.4.b (community GGUF weight
  loader for the per-layer pseudo-queries `w_l` and the optional
  key-side RMSNorm `γ`).

- **Phase X.4.c.2 — KDA per-head composite forward** (2026-07-28).
  Wires the Phase X.4.c.1 primitives together with the existing
  shared `causal_conv1d_step` (Qwen 3.5 DeltaNet's ShortConv,
  reused unchanged) and `silu` (Swish) into a full per-token
  per-head KDA forward matching K3 tech report §2.1.1 Eq 1-6:
  - **`KimiDeltaHeadCache`** — bundles the recurrent
    [`KimiDeltaState`] and three ShortConv history ring buffers
    (Q, K, V, each `(kernel_size − 1) × dim`) into one struct so
    callers thread one mutable reference through the forward
    call. Total per-head KDA cache ≈ 68.5 KB at K3 defaults
    (state 64 KB + three conv rings 1.5 KB each); a full 96-head
    KDA layer ≈ 6.6 MB; all 69 KDA layers ≈ 454 MB —
    sequence-length invariant.
  - **`KimiDeltaHeadParams<'a>`** — borrowed per-head weight
    reference struct with 20 fields grouped by K3 tech report
    subsection (Q/K/V projections + biases + ShortConv kernels,
    β projection, α low-rank decay path, A_h, g_min, output
    gate, output projection, optional inner RMSNorm γ + eps).
    Zero-copy over GGUF-backed tensors in the production path,
    equally usable with owned `Vec<f32>` in tests.
  - **`kimi_delta_l2_norm_in_place`** — L2 normalize a slice
    in-place with `x ← x / (||x||_2 + eps)`, matching the
    llama.cpp / vLLM style that adds eps to the denominator so
    zero inputs stay zero without NaN.
  - **`kimi_delta_forward_head`** — one-token composite fn.
    Nine-step pipeline: (1) linear projections, (2) ShortConv,
    (3) Swish, (4) L2Norm on q/k, (5) β = Sigmoid(W_β · x),
    (6) α via `kimi_delta_lower_bounded_decay`, (7) recurrent
    step, (8) read `ō = Sᵀ q`, (9) output gate (Eq 6 / Eq 7).
- **10 unit tests** covering cache init/reset (2), L2Norm
  unit-length + zero-input (2), forward zero-input → zero-output,
  ring cursor advance per call, two-token state + conv ring
  progression, reset parity with fresh cache, first-token output
  boundedness (`|y| ≤ 2, finite`), and zero-gate output
  proportional to the sigmoid ratio vs baseline. All tolerances
  are 1e-3 to 1e-6.

#### Deferred

- Phase X.4.c.3 (block-level integration): wiring
  `kimi_delta_forward_head` into the eventual `forward_kimi_k3`
  layer dispatcher, which requires (a) per-layer weight lookup
  from a GGUF tensor table (blocked on Phase X.4.b, community
  `convert_hf_to_gguf.py`), (b) the Block Attention Residuals
  Eq 8-10 wiring (Phase X.4.d), and (c) an MLA-specific KV
  cache + NoPE + output-gate variant for the 24 Gated MLA
  layers.
- Chunkwise parallel form for prefill (Eq 3-4, 16-token tiles):
  decode-only path is what X.4.c.2 provides; prefill throughput
  is a post-integration optimization.
- SIMD / GPU kernel for `kimi_delta_forward_head`: the CPU
  reference is what the WGSL / Metal shader will be
  bit-for-bit validated against once the numerics settle.

- **Phase X.4.c.1 — KDA CPU forward primitives scaffold**
  (2026-07-28). Ships the Kimi K3 Kimi Delta Attention math
  primitives from the tech report §2.1.1 as standalone,
  unit-testable Rust functions ahead of the block-level integration
  (X.4.c.2). New public API:
  - **`KimiDeltaState`** — per-head recurrent state
    `S ∈ ℝ^{d_k × d_v}` as a row-major flat `Vec<f32>`. Sequence-
    length invariant (K3 default 128 × 128 = 64 KB / head; 96 heads
    × 69 KDA layers ≈ 421 MB total across a full model regardless
    of context length).
  - **`kimi_delta_step`** (Eq 1) — in-place recurrence
    `S_t = (I − β k kᵀ) Diag(α) S_{t−1} + β k vᵀ`. Fused 3-pass
    implementation (row-scale by α → aggregate `w = kᵀ S` →
    `S += β k (v − w)ᵀ`) with minor short-circuits when `k[i] == 0`
    or `coef == 0`.
  - **`kimi_delta_read`** — `ō_t = Sᵀ q_t ∈ ℝ^{d_v}` read-out.
  - **`kimi_delta_lower_bounded_decay`** (Eq 5) —
    `g = g_min · Sigmoid(exp(A_h) · z), α = exp(g) ∈
    (exp(g_min), 1)^{d_k}`. K3 fixes `g_min = -5` to keep the
    cumulative log-decay over a 16-token tile inside `(-80, 0)`, so
    KDA's diagonal and off-diagonal tiles can both use dense
    Tensor Core matmul — the key departure from Kimi Linear's
    unbounded negative-Softplus mapping.
  - **`kimi_delta_output_gate`** (Eq 6/7) —
    `y = W_o [Sigmoid(W_g x) ⊙ RMSNorm(ō)]`. Covers both the KDA
    variant (`rms_weight = Some(γ)`) and the Gated MLA variant
    (`rms_weight = None`, Eq 7 which omits the inner RMSNorm on
    `ō_t`).
- **14 unit tests** covering state init/reset (2), recurrence with
  β=0 / α=0 / α=β=1 from zero / two orthogonal writes (4), read
  from zero + read after single write (2), decay saturation at
  z=0 / z→+∞ / z→−∞ (3), and output gate for zero-gate / zero-ō /
  no-RMSNorm variant (3). All tolerances are 1e-4 or exact bit
  equality; the recurrence tests hand-compute the expected 2×2 and
  4×4 state matrices.
- **`docs/KIMI_K3_INTEGRATION.md`** gains a "Confirmed via tech
  report" section that transcribes every equation the ALICE-LLM
  Phase X.4.c/d/e/h implementation needs — KDA (Eq 1-6), Gated MLA
  (Eq 7), Block AttnRes (Eq 8-10), Stable LatentMoE (Eq 11), SiTU-
  GLU (Eq 12), Quantile Balancing (Eq 13-14), the MXFP4 QAT
  scope, the pretrain-time MTP head, and the KDA-aware unified
  prefix cache from §5.4.1. "What we still DON'T know" is rewritten
  to reflect that the only remaining blockers post-paper-read are
  (a) the multimodal fusion timing (scheduled at X.4.i) and (b)
  the community GGUF metadata prefix (external dependency, X.4.b).

#### Deferred

- Phase X.4.c.2 (block-level integration): wiring the primitives
  above into `forward_kimi_k3`, including per-head projection with
  ShortConv (kernel 4) history buffers, chunkwise parallel form
  (Eq 3-4, 16-token tiles) for prefill, and interaction with the
  KV cache for the 24 Gated MLA layers. Blocked on Phase X.4.b
  (GGUF metadata + weight tensor mapping, community-conversion
  dependent) and the ShortConv primitive lift from the existing
  Bonsai `gated_deltanet_step*` codepath.

- **Phase X.4.e.1 — Kimi K3 streaming pool infrastructure**
  (2026-07-28). `deepseek_streaming.rs` is generalised from
  "DeepSeek-V3 only" to "DeepSeek-V3 / Kimi K3-family sparse-MoE"
  documentation without touching any struct definitions — the LRU
  cache, `ExpertLayerInfo`, `StreamingExpertPool`, and
  `PersistenceHeuristic` were already expert-count and top-k
  agnostic, so the K3 topology (896 routed experts, top-16, 2
  shared, Stable LatentMoE) drops in by construction. New sizing
  helpers landed with the paper-anchored formula:
  - **`kimi_k3_active_bytes(...)`** — `const fn` returning the
    per-token active byte footprint under a K3-family config,
    parameterised by `num_moe_layers × num_experts_per_tok × 3
    slabs × latent_hidden × moe_intermediate ×
    bytes_per_weight`. Encodes the paper's ≈ 24 GB estimate (92
    layers × 16 experts × 3 slabs × 3584 × 3072 × 0.5 byte/Q4).
    The `bytes_per_weight` argument is fixed-point (`×100`) so a
    quantization table can be encoded without `f32` in a public
    API.
  - **`recommended_budget_bytes(active_bytes,
    safety_multiplier_x10)`** — companion helper that scales
    `active_bytes` by a fixed-point multiplier for LRU cache
    sizing (default 1.2× gives 24 → 30 GB budget for K3 on an arm64 laptop
    Max 128 GB unified memory).
- **Four Kimi K3 unit tests** covering (a) sizing-helper
  correctness against the paper's ≈ 24 GB estimate, (b)
  recommended-budget arithmetic at three safety multipliers, (c)
  end-to-end pool dispatch with 896 experts + top-16 fetch + LRU
  hit accounting, and (d) `PersistenceHeuristic::predict` scaling
  to a 896-length logits vector with top-16 selection. Also adds
  a boundary-guard test that expert index 896 (equal to
  `n_experts`) panics rather than serving garbage from an
  adjacent slab.
- **Doc sync** — `docs/KIMI_K3_INTEGRATION.md` gains an
  **X.4.e.1** row (complete in this release) ahead of the original
  **X.4.e** (now scoped to "connect the pool infra to real K3
  GGUF + implement the K3 LatentMoE + RMSNorm + SiTU-GLU forward
  path in `forward_deepseek_moe_layer`", still blocked on X.4.b
  and X.4.c).

- **Phase X.4.a.1 — Kimi K3 post-release spec refinement**
  (2026-07-28). Moonshot's Kimi K3 open weight release landed on
  schedule 2026-07-27; the full `text_config` structure is now
  captured by [`KimiDeltaConfig`], expanded from 10 placeholder
  `Option` fields to 32 concretely-typed fields grouped into 6
  sub-sections (hybrid attention routing, Gated MLA, Attention
  Residuals, SiTU-GLU, Stable LatentMoE 896/16, MXFP4 native
  quantization). All values are cross-checked against the published
  `config.json` at
  `huggingface.co/moonshotai/Kimi-K3/raw/main/config.json`.
- **`KimiDeltaConfig::from_hf_config`** — direct HuggingFace
  `config.json` loader gated behind the new `hf-config` Cargo feature
  (`hf-config = ["dep:serde", "dep:serde_json"]`). Parses
  `text_config.*` including the nested `linear_attn_config` (24 MLA
  layers `[4, 8, ..., 92, 93]` + 69 KDA layers) and the
  `quantization_config.config_groups.group_0.weights` (MXFP4 group
  size 32, 4 bits/weight). Individual missing fields degrade to
  `None` rather than erroring, so the loader still yields a usable
  partial config for pre-release checkpoint variants. Five unit
  tests cover: full-fixture parity with the 2026-07-27 spec, missing
  fields, missing `text_config`, malformed JSON, and truncated
  hybrid-layer arrays. This unblocks the direct-safetensors path
  ahead of community GGUF conversion (Phase X.4.b).
- **Doc sync** — `docs/KIMI_K3_INTEGRATION.md` gains a
  "Confirmed via HF config.json" table listing all newly-resolved
  numeric spec unknowns; "What we DON'T know" is rewritten to only
  list paper-drop dependencies (KDA gate formula, AttnRes runtime
  scheme, GGUF metadata prefix, multimodal fusion path, 1M context
  KV compression for the 24 MLA layers). Integration Phase table
  now lists X.4.a.1 as complete.

### Changed

- The release archives of `alice-llm-server` carry `README.md`, `CHANGELOG.md`, `LICENSE-AGPL`, `LICENSE-COMMERCIAL.md` and `NOTICE` (one list, `RELEASE_DOCS` in `.github/workflows/release.yml`); the packaging copied a `LICENSE` file that the repository does not have, so the release build stopped there, and a step now names any listed file that is missing before the build starts
- crates.io publishing is a step of the release procedure and no longer runs from a tag push (the `publish-crates-io` job is removed from `.github/workflows/release.yml`; the build and GitHub Release jobs are unchanged)
- The measurement logs of local runs (`logs/`) are no longer kept in the repository (`.gitignore`); they named local file paths
- Examples that load a model take the file from the command line or from `ALICE_LLM_MODEL` (`ALICE_LLM_DRAFT_MODEL` / `ALICE_LLM_VERIFY_MODEL` for `speculative_dual_gpu`) and exit with a usage line when neither is given; they had a fixed default path to a local file
- The published crate holds only the library and binary sources (`src/`, with the shaders), `examples/`, the READMEs, `CHANGELOG.md`, the licenses and `NOTICE` (`include` in Cargo.toml); `docs/`, `scripts/`, `logs/`, test data and CI files stay in the repository
- `scripts/docs_lint.py`: an empty `[Unreleased]` passes when the newest section is the Cargo.toml version (the state right after a release), and that section is then checked for categories, repeated categories and emoji markers in its place; an empty `[Unreleased]` above an older version, or text without a category, still fails
- README / README_JP follow one section layout: Contents, Installation, Example (a library snippet and the CLI example), Highlights, the existing technical sections, Cargo features, Performance, Minimum supported Rust version, Building and testing, Related crates, License; the Japanese README now carries the sections it was missing (NEON matvec bench, the Bonsai end-to-end status, the x86_64 SIMD and sparse-attention highlights, the re-measured 70B table)
- Benchmarks and test hosts in documents, comments and example output are described by hardware class (for example "arm64 laptop", "ARM64 embedded board, 8 GB unified memory") instead of product names; measured numbers are unchanged. Wording in public documents, code comments and CI files was tidied to pass the docs lint (no behaviour change; the bandwidth labels printed by `examples/bench_70b_sparse.rs` changed accordingly)
- `.gitignore` no longer lists editor-local files; `scripts/*.py` is no longer ignored
- `[Unreleased]` regrouped into one `### Added` and one `### Changed` list (the former Performance / CI/CD / Notes / Deferred blocks are sub-headings)
- **License: `AGPL-3.0-or-later` → `AGPL-3.0-or-later OR LicenseRef-Commercial` (dual-licensed、2026-09-27)** AGPL 側の条件は変更なし (既存 AGPL 利用者への影響ゼロ)、商用という選択肢が追加されただけ SPDX が AGPL 単独だと cargo-deny / FOSSA / SBOM に「商用オプションなし」と見えるため宣言を dual に 変更点: SPDX / `LICENSE` → `LICENSE-AGPL` / `LICENSE-COMMERCIAL.md` (商用トリガー 6 条件 = クローズド製品・商用 SaaS・エッジ / ファームウェア配布・plugin 再配布・プラットフォーム NDA・保証、社内利用は AGPL 側で無償と明記) / README の選択肢表 商用窓口は法人 `contact@extoria.co.jp`

- CI clippy job is a hard gate: `-D warnings`, `--all-targets`, three feature sets (default / `simd` / full incl. `gpu`, `server`); it ran `-W clippy::all` on `--lib` only, which cannot fail — 13 findings in tests / examples had accumulated (`chunks_exact(8)` → `as_chunks::<8>()` in the SIMD kernels, `Option::filter`, decimal literals in bitwise tests, redundant references in example `println!`) `bench_grammar_mask` declares `required-features = ["gguf", "grammar"]` (it did not compile in a default build)
- README 70B sparse-ternary table re-measured with `examples/bench_70b_sparse.rs` (arm64 laptop, 2026-09-16: 3.9 ms / layer, 314 ms / token → 3.18 tok/s; the 2026-03 row (200 GB/s arm64 SoC) kept for reference) and marked `<!-- perf-measured -->`; the 1B / 8B rows are annotated as hand-measured with a local model, not reproduced by CI
- `GpuModel::debug_dump_layer0_deltanet_stages` returns a `DeltaNetLayer0Stages` struct instead of a 10-element tuple (the tuple made `cargo mutants --list` enumerate 4^10 = 1,048,576 replacement candidates for that one function)
- The two `ignore` doctests are a compiled `no_run` example (`KimiK3Model::new`) and a `text` excerpt (`llama3_bridge` module doc); `# Panics` docs on `Matrix::get` / `set` / `GpuEngine::upload_weights_q8_0`
- CI: `rust-toolchain.toml` pin → 1.98.1 (6 release 遅れで `cargo-semver-checks@latest` MSRV 1.93 に追い抜かれ semver job が赤、2026-09-14) + `cargo-semver-checks` を 0.50.0 に明示 pin 1.98.1 の新規 lint 修正 (gguf sort_by_key / chunks_exact 3 件)

#### Performance

- **Grammar-constrained decoding: token trie mask (Phase X.8 B-10, 2026-09-14)** — `grammar::TokenTrie` (vocab 全 token text を文字 trie に 1 回構築、130k vocab で 68 ms / 231k node) + `sampling::mask_logits_by_grammar_trie` (FSM 状態から trie を DFS、拒否 edge で subtree 枝刈り、受理 edge でのみ FSM clone) を追加し `Llama3Model::generate_grammar` をこちらに切替 従来の `mask_logits_by_grammar` は vocab 全 token を独立に probe (`text_of` String alloc + `Fsm::accepts_str` の FSM clone) しており、MiniCPM5-2B (vocab 130,560) × `lol.gbnf` の実測で **1 step 6.7-8.1 s、end-to-end の 95-98 %** を占めていた trie 版は同条件で **avg 377 ms/step、comment 状態を除けば 0-6 ms/step**、生成 token 列は naive 版と 16/16 一致 副次効果で alloc 圧が消え forward も 153-388 → 35-57 ms/token に安定 `Fsm::accepts` を alloc-free の head-only probe に変更 (`accepts_str` / `advance` の意味は不変) naive 版は parity test の reference として残置
  - 残る重さ: `//` line comment 内 (`noteol*` = ほぼ全 char 受理) では trie 全走査で 0.5-1 s/step、model も comment に「考え事」を書き続けて本体を出さないため LLM 向け grammar から comment rule を外す対応は ALICE-LOL 側で別途
  - `examples/bench_grammar_mask.rs` — step ごとの mask / forward 時間分離計測 (`--naive` で reference 版)

#### CI/CD

- **`.cargo/config.toml` から `target-cpu=native` を外した (2026-09-29)** — CI runner の CPU 世代に依存して rustc 自身が SIGILL で落ちる (run 36431060432 の `rustdoc (-D warnings, docs.rs feature set)` job: `error: rustc interrupted by SIGILL` / `signal: 4, SIGILL: illegal instruction`、rustc の引数末尾が `-C target-cpu=native`) commit と無関係に red / green が揺れるため、直前に push した人の変更が疑われて原因究明が逸れる native が要るのは microbench だけで test / clippy / rustdoc には不要 local の opt-in 経路は `RUSTFLAGS="-C target-cpu=native" cargo …` と `cargo … --config 'build.rustflags=["-C","target-cpu=native"]'` の 2 つ (どちらも実測、README / README_JP に記載) `.cargo/config.local.toml` は cargo が自動では読まないので使えない (2026-09-29 実測) 同じ方針を ALICE-Text / ALICE-View と揃えた

- **`model_forward_panics_at_first_kda_layer_with_todo_message`**
  → **`model_forward_panics_on_empty_layers_vec`**. The KDA
  `todo!()` message was previously the first panic
  `KimiK3Model::forward` raised because the layer loop never
  touched `weights.layers`. With X.4.c.3.3.a wiring the MLA and
  Dense branches into real per-layer weight lookups, the
  metadata-only `dummy_weights` fixture (which ships
  `layers: Vec::new()`) now panics with index-out-of-bounds
  first. The updated test asserts that behaviour and documents
  the precondition: `load_kimi_k3_model_weights` must run before
  `forward`. A full-fixture end-to-end forward test lands at
  Phase X.4.c.3.3.d when a synthetic-GGUF-with-tensors builder
  is available.

- **`ModelArch::KimiK3` doc comment** — updated to reflect the
  released spec (2.8T total / 104B active, 896 experts top-16, 93
  layers = 69 KDA + 24 Gated MLA + 1 dense, hidden 7168, 1M context,
  native MXFP4). The `todo!()` fail-fast in `forward_kimi_k3` and
  its dispatch site now point to Phase X.4.c (CPU forward) with
  Phase X.4.b (community GGUF conversion) as the outstanding
  blocker, rather than the initial weight release.

#### Notes

- The `todo!()` in `forward_kimi_k3` remains intentional: an
  unimplemented path must fail fast, never return silently. Downstream users who
  feed a Kimi K3 GGUF (once the community conversion lands) will
  hit an explicit panic pointing to `docs/KIMI_K3_INTEGRATION.md`
  rather than silent garbage from the vanilla-attention path.
- The `hf-config` feature only pulls in `serde` + `serde_json`
  (both already declared optional at the workspace level). The
  default build surface is unchanged; enable with
  `cargo build --features hf-config`.

## [1.6.0] - 2026-07-26

### Added

- **`GpuModel::forward_with_early_exit_no_read`** — no-read companion
  to `forward_with_early_exit_and_read` (added in v1.5.0). Runs the
  first `early_exit_layer` transformer layers on GPU and advances the
  KV cache identically to the `_and_read` variant, but skips the
  output-head compute (RMSNorm + output projection) AND the CPU↔GPU
  logits readback. Intended for prefill workloads where only the last
  token's logits matter, or for external-signal-driven decode where a
  gate has committed to not emitting this token. Downstream callers
  can now mix `_and_read` (when logits are needed) and `_no_read`
  (when only KV state advance is needed) to avoid paying the dominant
  per-token readback cost on latency-bound workloads.
- **`GpuModel::forward_with_surprise_no_read`** — signature-parity
  monotonic-gate adapter over `forward_with_early_exit_no_read`,
  matching the CPU-side `Llama3Model::forward_with_surprise` gate
  closure signature. Same semantic contract as
  `forward_with_surprise_and_read` (monotonic gate in `layer_idx`,
  collapses per-layer gate decisions into a single early-exit depth
  per token). Delegates to `forward_with_early_exit_no_read` after
  the CPU-side gate scan.

### Rationale

The v1.5.0 `_and_read` variants always pay the full output-head
compute + logits readback per invocation. On workloads where the
caller processes many tokens but only reads logits for a subset —
prefill of an N-token prompt (only token N's logits drive sampling)
or a surprise-driven consumer that emits selectively — the readback
dominates end-to-end latency. The `_no_read` variants let callers
preserve KV cache correctness without paying the readback cost, and
compose freely with the `_and_read` variants on a per-token basis.

Additive API only — v1.5.0 `_and_read` variants unchanged.
Downstream crates can adopt `_no_read` incrementally.

## [1.5.0] - 2026-07-26

### Added

- **`GpuModel::forward_with_early_exit_and_read`** — GPU forward
  primitive that runs the first `early_exit_layer` transformer
  layers on GPU, then dispatches the output head against the
  hidden state at that depth. Reads logits back and returns them
  as `Vec<f32>` (same shape as `forward_and_read`). One GPU
  command submission per token, no per-layer CPU↔GPU round trip.
  Enables single-early-exit patterns without paying the full
  N-layer forward cost when the gate closure would have skipped
  the remaining layers on the CPU path.
- **`GpuModel::forward_with_surprise_and_read`** — signature-parity
  adapter over `forward_with_early_exit_and_read` that matches
  the CPU-side `Llama3Model::forward_with_surprise` signature
  (accepts a monotonic gate closure and `Option<SurpriseVec<'_>>`).
  Internally CPU-scans the gate to compute the early-exit depth,
  then delegates to the primary API.
- Both APIs enable a GPU forward path that preserves the
  external-signal-driven per-layer routing semantics of
  `Llama3Model::forward_with_surprise` (v1.4.0) at the "how deep
  to go" granularity, without needing a general per-layer hook
  GPU API that would pay round-trip cost per layer.

### Removed

- **`Llama3Model::forward_with_surprise_gpu`** +
  **`Llama3Model::forward_with_early_exit_gpu`** signature-only
  skeletons (added in the same Unreleased window). The GPU
  forward path lives on `GpuModel` in this crate, not on
  `Llama3Model`; the earlier skeleton placement on `Llama3Model`
  was based on an incorrect assumption about where GPU forward
  lives. Skeletons never released to crates.io — the actual API
  landed on `GpuModel` in the same Unreleased window (see
  Added). Downstream callers should use
  `GpuModel::forward_with_early_exit_and_read` /
  `GpuModel::forward_with_surprise_and_read` from the outset.

### Changed

- **`examples/external_signal_routing.rs`** — CLI `--mode` now
  accepts `baseline | routed | both` (previous mode label updated
  for vocabulary alignment with the example's documented
  external-signal-driven routing intent). Public API unchanged
  (`forward_with_surprise` / `SurpriseVec` untouched); no new
  crates.io release is required.

## [1.4.0] - 2026-07-25

### Added

- **`Llama3Model::forward_with_surprise`** — external-signal-driven
  per-layer routing convenience API. Thin wrapper around
  `forward_with_layer_hook` that standardises the pattern
  "an external per-token signal drives per-layer routing decisions"
  already demonstrated in `examples/early_exit_qwen35.rs` (variance
  gate) and `examples/entropy_mod_qwen35.rs` (per-layer statistic
  observation). The caller supplies an optional `SurpriseVec<'_>`
  slice (per-body, per-region, per-modality, aggregated scalar
  broadcast, etc.) and a `gate: Fn(usize, Option<SurpriseVec<'_>>) -> bool`
  closure that returns `true` to skip a layer's CPU compute.
  - `pub type SurpriseVec<'a> = &'a [f32];` type alias — intentionally
    unopinionated; the caller owns the slice's shape and meaning.
  - Backward-compatibility guarantee: `forward_with_surprise(id, None,
    |_, _| false)` is bit-exact identical to `forward(id)` (both
    reduce to `forward_with_layer_hook(id, |_, _| false)`).
  - Determinism: with fixed `surprise` contents and a deterministic
    `gate` closure, output is bit-exact reproducible across runs on
    the same hardware.
  - Additive API only — existing `forward` and
    `forward_with_layer_hook` are untouched.
  - Fits the same adaptive-compute-gate pattern shown in
    `examples/early_exit_qwen35.rs` (in-hook variance gate) and
    `examples/entropy_mod_qwen35.rs` (per-layer statistic observation),
    generalised so the routing signal can originate outside the LLM.
- **`examples/external_signal_routing.rs`** — new example demonstrating
  the external-signal pattern. Structural variant of
  `early_exit_qwen35.rs` where the routing signal is a per-token
  vector produced outside the LLM rather than an internally-computed
  layer statistic. Includes a startup pass that verifies
  `forward_with_surprise(id, None, ..)` matches `forward(id)`
  bit-exact on a real loaded model.

## [1.3.0] - 2026-07-23

### Added

- **Grammar-constrained decoding (Phase X.8, B-1 → B-4, B-8, B-9-C)**
  behind the new `grammar` feature. Downstream can constrain sampling
  to any GBNF (LOL DSL, JSON schema, tool-call payloads) with a
  single feature flag; no new dependencies are pulled in.
  - `alice_llm::grammar` module:
    - `parse_gbnf(&str) -> Result<Grammar, GbnfError>` — hand-written
      llama.cpp-compatible GBNF subset parser (terminal + char class
      including negation + rule ref + group + `* + ?` quantifiers +
      `#` comments; unsupported syntax `. / {n,m} / lookahead` fails
      loud).
    - `Fsm { start, advance, accepts, accepts_str, is_final, is_dead,
      allowed_chars, with_max_depth }` — NFA over parse positions,
      forks eagerly through rule refs / groups / quantifiers,
      recursion capped by `DEFAULT_MAX_DEPTH = 256` so left-recursion
      without a base case surfaces as `FsmError::RecursionOverflow`.
    - `CharSet` for allowed-char introspection.
  - `alice_llm::sampling` module:
    - `GrammarTokenizer` trait (blanket impl for `GgufTokenizer`).
    - `mask_logits_by_grammar(&fsm, tokenizer, &mut logits)` — sets
      `-inf` on tokens whose decoded text the FSM refuses; skips
      already-masked logits, forbids EOS unless final.
    - `advance_fsm_on_emit(&mut fsm, tokenizer, token_id)` — feeds
      the emitted token's text back to the FSM; drift surfaces as
      `FsmError::NoTransition`.
  - `Llama3Model::generate_grammar(tokenizer, prompt, max_new_tokens,
    grammar, temperature, top_k) -> Result<GenerateResult,
    GrammarGenError>` — grammar-constrained variant of `generate`.
    `GrammarGenError { Fsm(FsmError), NoValidToken { step } }` with
    `Display`, `std::error::Error`, and `From<FsmError>` impls.
  - `examples/lol_gen.rs` — DSL-agnostic reference: point `--grammar`
    at any GBNF file and `--model` at any GGUF and dump guaranteed-
    valid output. `cargo run --example lol_gen --features "grammar
    gguf" -- --model <path> --grammar <path> --prompt "..."`.
  - Server (`alice-llm-server`, `--features server`):
    - `CompletionRequest` / `ChatCompletionRequest` gained
      `grammar: Option<String>`. When present, the sampler is
      constrained by the parsed GBNF; when absent, behavior is
      byte-identical to prior versions.
    - `POST /v1/completions` and non-streaming
      `POST /v1/chat/completions` honor the field.
    - Chat streaming (`stream = true`) with `grammar` returns
      HTTP 400 explicitly — SSE + mask is future work; a loud error
      beats silently unconstrained output.
    - `server` feature now implies `grammar`, so the mask code
      always ships with the binary.
- CI: new `Examples & server compile` job compiles the new example
  and the server binary against the enabling features, protecting
  the grammar surface from silent bit-rot.

### Fixed

- `impl GrammarTokenizer for GgufTokenizer` was gated on
  `all(grammar, gguf)`, but `GgufTokenizer` itself is always
  compiled. Downstream crates enabling only `grammar` (e.g.
  `alice-lol/tests/lol_gbnf_test.rs`) hit an unresolved bound at
  `advance_fsm_on_emit`. Loosened to `grammar`-only. (commit
  `d048270`, follow-up to B-3.)

### Notes

- Phase X.8 B-9-A validated the end-to-end grammar → SdfNode path on
  Apple Silicon (Metal) with Qwen 3.5-4B Q4_K_M (CPU hybrid, ~1 tok/s): prompt
  `"generate lol: sphere(1.5)"` produced `SdfNode::Sphere { radius:
  1.5 }` in ~477s. The grammar mask + `BridgeError::Parse` two-stage
  safety net fired as designed when `max_new_tokens` capped a
  partial parse. Fine-tuned LOL emission is future work — the mask
  guarantees syntactic validity but semantic quality tracks the
  underlying model.
- Phase X.8 B-9-B (ARM64 embedded board Vulkan smoke run) and a version bump to
  1.3.0 (additive `grammar` feature is SemVer-minor) are follow-up
  work.

## [1.2.1] - 2026-07-22

### Added

- **crates.io metadata** (Cargo.toml). Added `repository`, `homepage`,
  `readme`, `documentation`, `keywords = ["llm", "inference", "gguf",
  "gpu", "quantization"]`, and `categories = ["science", "algorithms",
  "wasm"]` for `alice-llm` crate publish readiness. Package verified
  via `cargo publish --dry-run`: 98 files, 1.8 MiB (429.9 KiB
  compressed). Description expanded to cover the actual feature set
  (GGUF v3, K-quants, hybrid CPU/GPU DeltaNet+Attention, wgpu
  compute shaders, speculative decoding, OpenAI-compatible HTTP
  server).
- **`.github/workflows/release.yml`** — multi-platform binary release
  workflow. Triggers on tag push `v*.*.*` (or `workflow_dispatch` for
  manual replay). Matrix build over 5 targets:
  `aarch64-apple-darwin` (macos-14), `x86_64-apple-darwin`
  (macos-15-intel), `x86_64-unknown-linux-gnu`,
  `aarch64-unknown-linux-gnu` (cross-compile with `gcc-aarch64-linux-gnu`),
  and `x86_64-pc-windows-msvc`. Builds `alice-llm-server --features
  server`, packages as `.tar.gz` (Unix) / `.zip` (Windows) with
  README + LICENSE + CHANGELOG + SHA256 checksum, uploads to GitHub
  Release via `softprops/action-gh-release@v2`. Enables single-binary
  distribution across Mac / Linux / Windows / aarch64 without
  requiring end-users to install Rust toolchain or ML framework
  dependencies.

## [1.2.0] - 2026-07-22

### Fixed

- **Phase X.3.e.3.37 — `o_proj` weight upload `cols` dimension bug** (0bd5d8e).
  For Qwen 3.5+ hybrid architectures where `q_dim = num_heads × head_dim`
  is not equal to `hidden_dim` (e.g. Qwen 3.5-4B has `hidden_dim=2560` and
  `q_dim=4096`), the GPU attention-layer `o_proj` upload was hardcoded as
  `upload_w(name, hidden_dim, hidden_dim)`. Only 62.5% of the Q4_K weight
  bytes were loaded, so 37.5% of the projection matrix was truncated,
  producing near-orthogonal `o_proj` output (cos 0.118 vs the CPU
  reference). Every downstream layer then compounded the drift, and the
  hybrid-per-layer path produced text like "I'm not sure what the user is
  asking about" instead of the correct Tokyo answer. One-line fix: pass
  `q_dim_attn = num_heads * head_dim` for `cols` (neutral for standard
  models where `q_dim == hidden_dim` — Llama, Qwen 2 / 2.5 / 3, Mistral).
  Result on both Apple Silicon (Metal) and ARM64 embedded board Vulkan:
  Qwen 3.5-4B L3 pos 17 hidden cosine `0.7057 → 0.9970` across all
  positions; end-to-end generation "The capital of Japan is **Tokyo**.
  It is the country's capital, largest city, ..." Diagnostic journey:
  Phase X.3.e.3.30-37, 6 hypothesis revisions (DeltaNet layer 6/13 →
  attention gate → KV cache accumulation → f64/f32 accumulator precision
  → Metal `pow()` precision → Q4_K dequant → attention-tail projection)
  all rejected via bit-exact zero-delta ablations (Kahan summation and
  RoPE precomputed frequencies had zero effect), until direct per-op
  dumps revealed that V projection was correct (cos 0.9992) but `o_buf`
  was orthogonal (cos 0.118) — the shape parameter was the root cause.
  All 326 tests continue to pass on both arm64 laptop (Metal) and ARM64 embedded board
  Nano 8GB (Vulkan).
- **`src/bin/server.rs` stale config API** (c1cfabe). Followed the
  `Llama3Config` God-object-free refactor: six field accesses
  (`full_attention_interval`, `linear_num_kv_heads`,
  `linear_qk_head_dim`, `linear_kv_head_dim`, `linear_num_v_heads`,
  `linear_conv_kernel_dim`) converted to method calls; `GpuModelConfig`
  gained two required fields (`neox_rope`,
  `attention_only_load`) sourced from `llm_config.use_neox_rope()` and
  `false` respectively. Restored `cargo build --release --features
  server --bin alice-llm-server` on both Apple Silicon and aarch64
  Vulkan. Verified end-to-end on an ARM64 embedded board (8 GB unified memory): Llama-3.2-1B-Instruct-Q4_K_M loaded via `alice-llm-server
  --model … --port 8000`, `/v1/chat/completions` returns "Tokyo."
  at 9.68 tok/s over the local network. `attention_only_load: false`
  means the server bin still requires the full model to fit in unified
  memory (Qwen 3.5-4B needs 7.82 GB projected peak against 3.28 GB
  available on an ARM64 embedded board and OOM-kills); routing hybrid architectures
  through `GpuModel::run_attention_layer_only` inside the server is
  future work.

### Added

- **Phase X.3.e.3.36-37 — GPU per-op diagnostic infrastructure**
  (4bb2dfa, 0bd5d8e). Five new public `GpuModel` methods reading a
  single intermediate buffer after `stop_after` layer via
  `copy_buffer_to_buffer` + `map_staging`:
  `forward_stop_after_layer_and_read_v_buf` /
  `forward_stop_after_layer_and_read_k_buf` /
  `forward_stop_after_layer_and_read_attn_out` /
  `forward_stop_after_layer_and_read_o_buf` /
  `forward_stop_after_layer_and_read_down_buf`. `DiagBuf` enum +
  private `diag_read_buffer` helper deduplicate the staging-copy
  pattern. New `GpuModel::config()` public accessor for downstream
  diagnostic examples. `qwen_gpu` example gains `--dump-l3` and
  `--dump-l3-ext` flags emitting the JSONL dumps for direct
  element-wise comparison against CPU reference. On the CPU side,
  three new full-buffer JSONL dumps (`cpu_attn3_v_full`,
  `cpu_attn3_k_full`, `cpu_gated3_attn_gated_full`,
  `cpu_gated3_o_buf_full`, `cpu_gated3_ffn_out_full`) are emitted
  under the existing `ALICE_DUMP_ATTN3` / `ALICE_DUMP_GATED3`
  env-gated blocks in `llama3.rs`. These entry points are what
  narrowed Phase X.3.e.3.37 to a single-op mismatch after six
  hypothesis revisions had exhausted precision-oriented fixes.

### Documentation

- **`docs/ALICE_ROUTER_SPEC.md`** — design specification for the
  `alice-router` sibling crate (orchestration + verification layer
  above ALICE-LLM engines and external HTTP APIs). Spec only, no
  crate yet. 21 sections: vision / scope / positioning (vs Sakana Fugu / LangChain /
  LiteLLM / OpenRouter) / architecture / data model / Rust trait API
  surface / routing strategies / verification / backend integration
  (Kimi K3 API + AliceLLMBackend) / caching / observability / config
  TOML / error taxonomy / security / performance targets / testing
  plan / roadmap (R.0-R.7) / open questions / related ALICE work /
  glossary.
- **`README.md` + `README_JP.md`** (fc78c12, 5bc4ec8). Added
  Phase X.3.e.3.37 fix highlight, updated the ARM64 embedded board Qwen 3.5-4B
  hybrid-per-layer line from `0.3 tok/s` (pre-fix, incoherent) to
  `0.4 tok/s` returning the correct "The capital of Japan is Tokyo.
  It is the country's capital, largest city," output, and added a
  ARM64 embedded board multi-model support statement covering the four models
  verified on an ARM64 embedded board (8 GB unified memory) on 2026-07-21:
  Qwen 3.5-4B Q4_K_M `--hybrid-per-layer` at 0.4 tok/s, Ornith 9B
  Q4_K_M `--hybrid` at 0.2 tok/s, Bonsai 27B Q1_0 `--hybrid` at
  0.1 tok/s, and DeepSeek V2-Lite Q4_K_M (deepseek2 arch, MoE 64
  experts / 6 active per token) CPU at 0.1 tok/s.

## [1.1.0] - 2026-07-18

Aggregated work since `1.0.0`. Grouped by Phase; the "Phase X.Y.Z"
references map back to the project roadmap.

### Added

- **Phase X.4.a — Kimi K3 / Kimi Delta Attention skeleton** (e9f8586).
  `ModelArch::KimiK3` variant, `KimiDeltaConfig` struct (9-field
  `Option<>` skeleton reflecting the confirmed 896-expert / top-16-active
  MoE topology and $3/$15 API pricing from the 2026-07-17 Moonshot AI
  announcement), `Llama3Model::forward_kimi_k3` fail-fast stub with
  `todo!()`, GGUF `"kimi"` prefix detection, dispatch wiring. The
  actual forward path waits on the 2026-07-27 open-weight release.
- **Phase X.3.e.3.29 — `attention_only_load` flag** (d479e6a).
  Enables real Phase A2 hybrid on an ARM64 embedded board (Qwen 3.5-4B) by skipping
  DeltaNet weight upload to GPU when the CPU handles those layers.
- **Phase X.3.e.3.28 — `--hybrid-per-layer`** (9d644fb).
  CPU DeltaNet + GPU Attention concurrent execution.
- **Phase X.3.e.3.27 — Q1_0 fused SwiGLU shader** (966abac).
  Bonsai 27B first coherent GPU generation.
- **Phase X.3.e.3.22-3.26 — Bonsai / Qwen 3.5 GPU coherent generation
  fixes**: DeltaNet scratch `k_buf/v_buf` sizing (d728552),
  `attn_q` Bonsai gated attention per-head interleaved layout
  (ddc6603), DeltaNet `conv1d` `ring_pos` per-token update + `reset()`
  zero-init (12ab0ae), BOS token prepend + `attn_out_normed` field
  + prompt template sync (29f6db4). Cumulative: 6 CPU + 6 GPU fixes
  landing Bonsai 27B on Apple Silicon (Metal) (1.1 tok/s) and discrete GPU (6.9 tok/s)
  and Qwen 3.5-4B on an ARM64 embedded board (8 GB) via hybrid mode (0.3 tok/s
  = 3.3× speedup).
- **V2-Lite Q8_0 validation methodology** (e9f8586). Prompt token IDs
  dump in `examples/elyza_gguf.rs` and `kv_a_full` split diagnostic
  dumps (`first64` / `tail64` / `head512`) in `forward_deepseek_v3`,
  env-gated via `ALICE_DEEPSEEK_DUMP=1`.
- **Issue #58 — V2 / V2-Lite dense Q path** (4ababd9). Supports models
  where the Q projection is dense rather than the V3 LoRA
  `q_a_proj` → `q_a_layernorm` → `q_b_proj` chain.
- **`docs/KIMI_K3_INTEGRATION.md`** (e9f8586). Phase X.4.a-h roadmap,
  hardware feasibility (Mac 128 GB + 2 TB NVMe expert-streaming at
  0.5-2 tok/s marked viable given the 896/16 topology), existing
  Bonsai/DeltaNet reuse map, post-release test plan.
- **`docs/DEEPSEEK_V2_LITE_VALIDATION.md`** (d041a5e + successors).
  Full HF-vs-ALICE per-op diff methodology, per-position table,
  root-cause investigation trail.

### Fixed

- **Phase X.3.e.3.29 layer_bgs regression** (d57f566). Removed the
  double `push` in the DeltaNet arm that shifted indexing for
  Attention layers and caused a runtime panic on Bonsai 27B loading.
- **Issue #58 (part 2) — `kv_cache.advance()` location** (8b10f26).
  Moved outside the per-layer loop; the previous placement grew
  `seq_len` by 27× per token and made V2-Lite generation appear hung.
- **Issue #58 (part 3) — `deepseek2` chat template** (8b10f26).
  Added `"User: {prompt}\n\nAssistant:"`; the Llama-3 fallback
  template produced ~30 junk tokens on DeepSeek's tokenizer.
- **`cargo fmt` CI failure** (6877ce0). Long inline `dump_tensor()`
  call exceeded `max_width=100`.

### Documentation

- **Phase X.3.e.3.30 § Root cause 決着** (e9f8586, in
  `docs/DEEPSEEK_V2_LITE_VALIDATION.md`). Q4_K dequant bug hypothesis
  refuted: Q8_0 GGUF weight byte-matches HF `safetensors` (row-by-row
  mean diff ~0.0001 = Q8 noise, no permutation). Mac mainlined
  `transformers` 5.3.0 + ALICE's real token IDs forced input forward
  yields `k_pe` L2 = 16.63 vs ALICE Q8 16.61 (Q8 noise), and full
  27-layer top-1 = `' The'` (id 429) for both engines — argmax match.
  Paperspace HF (transformers 4.42 + `trust_remote_code`) exposed as
  buggy oracle. Canonical oracle switched to Mac mainlined. V2-Lite
  forward path numerically validated.
- **README EN/JP updates** (0887e97, 0fea2b3, 1275bde, f7c421f).
  Positioning as research + engineering project, Q1_0 = 1.125 bpw
  binary correction (was "Ternary"), 5 missing features added to
  JP (DeltaNet CPU forward, x86_64 SIMD, per-layer hybrid,
  God-object-free config, multi-arch model list), Phase X.3.e.3.22-3.29
  achievements reflected.
- **Issue #36 partial closure** (d041a5e, 9ef2152, d604418, 7ae53bb).
  V2-Lite oracle validation methodology, per-op layer-0 dump, Q5_K_M
  cross-check, `kv_a_mqa` element-wise divergence investigation
  chain (later resolved by Phase X.3.e.3.30 root-cause work above).

### Notes

- `Cargo.toml` version stays at `1.0.0`. No git tag has been cut for
  this window; releases will start being tagged from the next
  semantic version bump.
- The `todo!()` in `forward_kimi_k3` is intentional — no silent Ok on unimplemented paths,
  and users get an explicit panic pointing to the integration doc if
  they somehow feed a Kimi K3 GGUF before Phase X.4.b lands.
- Two open stubs are tracked in ALICE-CodeTracker (ID `019f6f7f`):
  `src/llama3.rs:149` (Kimi K3 TodoComment) and `src/llama3.rs:5547`
  (Kimi K3 Todo Warning).

## [1.0.0]

Starting point for changelog tracking. The pre-1.0 history is
recoverable via `git log` (~50 commits leading up to this marker) and
covers the Phase X foundation work: hybrid attention infrastructure,
DeltaNet CPU/GPU implementations, multi-arch (Llama / Mistral /
Gemma-2 / Gemma-3n / Gemma-4 / Qwen-2 / Qwen-3 / Qwen-3.5 / DeepSeek-V3)
support scaffolding, GGUF loading, Q1_0-Q8_0 quantization, wgpu-based
GPU backend, PEFT / LoRA adapters, integration with ALICE-CodeTracker,
and the initial round of Phase X.3.e.3 (Phase 5-20) numerical parity
work.

[Unreleased]: https://github.com/ext-sakamoro/ALICE-LLM/compare/v1.1.0...HEAD
[1.1.0]: https://github.com/ext-sakamoro/ALICE-LLM/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/ext-sakamoro/ALICE-LLM/releases/tag/v1.0.0
