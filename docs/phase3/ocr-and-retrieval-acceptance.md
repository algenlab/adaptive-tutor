# OCR、版面结构化与检索评测验收（Phase 3）

## 1. 本阶段交付

扫描型 PDF 不再被当作“空内容”直接入库。摄取管线会先用 `pypdf` 做质量检查：

```text
上传 PDF
  -> 可提取文本质量门控
  -> 正常文本：直接解析、递归切分、建立 RAG 索引
  -> 文本不足：调用 PaddleOCR-VL 异步任务
      -> Markdown + 图片本地化 + 表格/公式/图表证据
      -> 再次质量检查 -> 解析、切分、建立 RAG 索引
```

实现位置：

- `apps/api/services/ingestion/ocr_paddle.py`：提交、轮询和下载 PaddleOCR 异步任务；密钥和临时签名 URL 都不会落入课程内容或 OCR 产物。
- `apps/api/services/ingestion/pipeline.py`：在 PDF 质量门控失败时转入 OCR；未配置时安全失败并给出可操作错误，不会以坏文本回答问题。
- `apps/api/services/parser/pdf.py`：保留页号，把 Markdown 表格拆成有列名、行区间和分块序号的表格节点；公式、图片和 OCR 提供的图表文字证据成为独立节点。

## 2. 启用云端 OCR

`requests` 已加入 API 依赖。把下列内容仅写入本机 `.env` 或部署平台的 Secret，随后重启 API：

```dotenv
PADDLEOCR_API_TOKEN=<你的 PaddleOCR token>
PADDLEOCR_MODEL=PaddleOCR-VL-1.6
PADDLEOCR_USE_CHART_RECOGNITION=true
PADDLEOCR_ARTIFACT_DIR=./.data/ocr
```

`.data/ocr/` 已被 Git 忽略。OCR 结果中的图片下载到这里；数据库/RAG 节点只保存本地产物路径、页号和结构化元数据。不要把 token 写进代码、评测数据或 Git。

## 3. 结构化边界

| 内容 | 入库方式 | 可用于 RAG 的信息 |
| --- | --- | --- |
| 扫描件文字 | PaddleOCR 输出 Markdown | 文本、页号、标题层级 |
| Markdown 表格 | 按行分块，重复列头；超长单行转为带列名的 continuation | `columns`、`row_start`、`row_end`、`row_count` |
| 公式 | 独立 formula 节点 | 原始 LaTex/Markdown 文字 |
| 图、图表、流程图 | 图片本地化；仅采信 PaddleOCR 已返回的文字证据 | 图片路径、页号、provider evidence |

“图表理解”不是系统自行猜测图意：只有当 OCR 服务返回标题、坐标、图例或解析文字时才写入可检索证据。若服务未给出语义，系统只保留图片位置，Tutor 应明确说明不能从图中可靠推出结论。真实线上启用后，应从上传结果抽查一份含图和一份含复杂表格的 PDF，确认供应商返回字段与当前适配器一致。

## 4. 真实文档与自动化验证

已用两类真实公开 PDF 做前置抽查：CS229 SVM 讲义是可选中文本，直接进入文本解析；CS229 PCA live notes 是手写/图像为主，`pypdf` 提取为 0 字符，因此会触发 OCR 回退。PDF 页面曾用 Poppler 渲染人工确认这一区别。

自动化测试覆盖：

- 模拟 PaddleOCR 的提交、轮询、JSONL 结果和图片下载，确认 token 与远程 URL 不会写入产物；
- 90 行表格切分，确认每块在 500 token 上限内并保留列和页号；
- 质量门控失败后 OCR 成功再入库的完整摄取路径；
- PDF 质量、递归切分、RAG 检索、摄取和 Agent 回归。

模拟契约测试不能替代云端验收：当前代码没有把聊天中出现的密钥写入环境，也没有据此调用真实 OCR 服务。配置自己轮换后的 token 后，上传 PCA live notes 即可完成一次真实验收。

## 5. V2 检索标注集

`evals/retrieval_cs229_v1/annotations.json` 现有 36 条问题。它们是公开 Cross Validated（Stack Exchange）学习社区的真实提问标题，每条保留 canonical URL，并人工映射到三份公开课程 PDF 中稳定的标题/文本锚点。

这 36 条**不是 AdaptiveTutor 的真实用户或在校学生数据**，因此不能用于声称学生学习效果。它们的价值是先验证：课程材料变动、树节点重建后，检索策略是否仍能找到人工标注的证据。若要做“真实学生问题”集，后续须取得授权、脱敏、两名标注者独立标注并记录裁决。

在两次重建完全一致、Top-5、关闭 LLM query rewrite 和 embedding provider 的条件下，结果如下：

| 策略 | Recall@5 | Precision@5 | MRR | nDCG@5 |
| --- | ---: | ---: | ---: | ---: |
| focused hybrid（single query） | 0.3730 | 0.0889 | 0.3343 | 0.3177 |
| RRF | 0.3452 | 0.1000 | 0.2894 | 0.3374 |
| RRF + facet quota | 0.3294 | 0.1000 | 0.1565 | 0.2371 |
| 当前 adaptive 实验规则 | 0.3730 | 0.0889 | 0.3204 | 0.3085 |

结论：单一、聚焦问题的首答默认仍走 `hybrid_search()`；RRF 与 facet quota 保留作“扩大搜索/显式比较型问题”的实验策略。当前简单 adaptive 路由没有在全体指标上获胜，因此没有被包装成收益结论或强制设为默认。

重新构建与复跑：

```powershell
$env:PYTHONPATH = "apps/api"
apps/api/.venv312/Scripts/python.exe -m services.evaluation.build_retrieval_corpus --user-id <UUID> --fixtures-dir .data/fixtures
apps/api/.venv312/Scripts/python.exe -m services.evaluation.retrieval_benchmark --course-id <UUID> --k 5
```

详细机器可读结果在 `evals/retrieval_cs229_v1/baseline_results.json`。
