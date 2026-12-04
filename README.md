# law_agent

回答《勞動基準法》問題的 AI agent。以 LangGraph 組成，用 RAG 檢索法條，回答時標出依據的條號。

這個 repo 的重點在**怎麼切段**。法條不適合一條切一段：

- 條文會互相引用。第 24 條的加班費要搭配第 32、36 條才知道在算什麼。
- 母法只講原則，怎麼算寫在施行細則。「特休沒休完要折發工資」在母法第 38 條，一日工資怎麼算、多久內要給在施行細則第 24 條之 1。
- 違反的後果集中在罰則章。第 79 條一條就引用了 34 條其他條文。

一條一段時，檢索常常只拿到其中一塊，模型就拿不完整的依據作答。這裡改用 **dependency forest**：把兩部法規一起解析，要一起讀的條文組成一棵樹，一棵樹是一個檢索單位。

## 做法

```
條文 (母法 98 條 + 施行細則，現行共 161 條)
   │  rag/references.py   用規則抽出明文引用 → 引用圖 (178 條邊)
   ▼
引用圖
   │  LLM 依引用關係與主題提出分組，並為每棵樹寫「應用情境」→ 人工審閱
   ▼
data/forest.json  (32 棵樹)
   │  rag/index.py        向量化的是每棵樹的標題、應用情境、典型問法
   ▼
Chroma
   │  rag/retriever.py    命中後回傳整棵樹的條文全文（依樹狀排列）與相關罰則
   ▼
LangGraph agent
```

幾個設計決定：

- **預設只向量化應用情境，條文在命中後才帶回。** 使用者問的是「特休沒休完可以換錢嗎」，條文寫的是「年度終結或契約終止而未休之日數，雇主應發給工資」。應用情境用白話描述什麼問題會用到這組條文，和問題的說法比較接近。設定 `FOREST_EMBED=full` 可以把整棵樹的條文全文也一起向量化；評測會同時比較這兩種做法。
- **樹的形狀存在 `forest.json`，交給模型時照樹排。** 每條條文掛在它補充或引用的那一條下面，例如施行細則第 24 條之 1 緊接在母法第 38 條之後，標題上註明「補充勞基法第38條」。形狀先由引用圖推導，條文裡沒寫條號的關聯由人指定。法條的引用其實是圖不是樹：一條引用好幾條時只掛在其中一條下面，其餘在標題上註明「另引用」。條文內容一字不改。
- **同一條可以出現在多棵樹。** 第 39 條（假日工資）同時屬於例假、國定假日、特別休假三棵樹。直接取引用圖的連通分量行不通：第 79 條會把一百多條連成一大塊。
- **罰則由程式附加，不靠人工分組。** 每棵樹被取回時，程式依引用圖找出提到這棵樹條文的罰則，而且只留相關的那幾款。
- **兩部法規一起解析。** 施行細則裡「本法第三十八條」指母法，沒寫「本法」的條號指細則自己；別部法規的條號（例如勞工退休金條例第十一條）不建立引用。

森林的初稿由 LLM 提出，再由人審閱；審閱狀態記在 `data/forest.json` 每棵樹的 `reviewed` 欄位，審閱用的清單在 [docs/forest_review.md](docs/forest_review.md)。`scripts/propose_forest.py` 是「請模型提出初稿」這一步的可重現版本，結果寫到另一個檔案，不會覆蓋審閱過的森林。

## Agent

和 [shift_scheduling_agent](https://github.com/quantum-craft/shift_scheduling_agent) 同一個架構：`law_agent`（模型）與 `law_tools`（工具）兩個節點來回，直到模型不再呼叫工具。圖的結構由 `langgraph-gen` 從 `agent/spec.yml` 產生。

| 工具 | 用途 |
|---|---|
| `search_labor_law(query)` | 檢索相關的條文組。查回來的內容不夠時，模型可以換個說法再查 |
| `get_article(law, article)` | 依條號取單一條文，例如「勞基法第 84 條之 1」 |

## 執行

需要 [uv](https://docs.astral.sh/uv/) 和 Python 3.11。以下用本機的 [Ollama](https://ollama.com) 執行，不需要任何 API key。

```bash
ollama pull bge-m3            # embedding 模型，1.2 GB
ollama pull glm-4.7-flash     # 對話模型，需支援 tool calling

uv sync
cp .env.example .env
uv run pytest                 # 37 個測試，不需要模型

uv run python scripts/ask.py "特休沒休完，年底可以換成錢嗎？"
```

第一次查詢時會自動建立向量索引（`data/chroma/`）。條文、森林或 embedding 模型有變動時會自動重建。

啟動 LangGraph server：

```bash
uv run langgraph dev
```

```bash
curl -s -X POST http://127.0.0.1:2024/runs/wait \
  -H 'content-type: application/json' \
  -d '{"assistant_id":"law_agent","input":{"messages":[{"role":"user","content":"公司要我休息日來上班四小時，工資怎麼算？"}]}}'
```

### 切換模型

在 `.env` 設定，對話模型與 embedding 模型分開選：

| 變數 | 可用的值 |
|---|---|
| `LLM_PROVIDER` | `ollama`（預設）、`openai`、`anthropic`、`azure` |
| `EMBEDDING_PROVIDER` | `ollama`（預設）、`openai`、`azure`、`hash` |
| `RETRIEVAL_MODE` | `forest`（預設）、`articles`（一條一段，對照組） |
| `FOREST_EMBED` | `scenario`（預設）、`full`（應用情境加條文全文） |

`hash` 是不用模型的字元雜湊向量，只比對字面，用途是讓測試能在沒有模型的環境跑完整條流程。

## 評測

`evaluation/questions.json` 有 50 題，每題標了「完整回答必須看到的條文」。分四類：單一條文 16 題、跨條文 9 題、母法加施行細則 18 題、含罰則 7 題。

```bash
uv run python -m evaluation.run_eval --show-misses
```

比較「一條一段」與「dependency forest」在不同取回筆數下的結果。主要指標是**完整率**：必須看到的條文全部被取回的題數比例。另外列出平均召回、命中率，以及取回內容的平均字數（交給模型的 context 成本）。為了確認效果不是來自樹上附的典型問法，另有一組把典型問法拿掉的對照；還有一組把條文全文也一起向量化。

## 資料

- 條文來自[全國法規資料庫](https://law.moj.gov.tw)：勞動基準法（2024-07-31 修正）、勞動基準法施行細則（2024-03-27 修正），透過 [kong0107/mojLawSplitJSON](https://github.com/kong0107/mojLawSplitJSON) 整理的 JSON 取得。
- `scripts/convert_moj_json.py` 把法規 JSON 轉成 `data/laws/` 下的格式，保留項、款、目的層次。

## 限制

- 只收這兩部法規。請假天數（勞工請假規則）、勞退新制（勞工退休金條例）、育嬰留職停薪（性別平等工作法）等不在範圍內；系統提示要求模型遇到這類問題時直接說查不到。
- 引用圖只處理寫得出條號的引用。沒有寫條號的實質關聯靠審閱森林時補上。
- 評測題目、標準答案和森林的初稿出自同一個作者，題目的說法刻意不照抄樹上的典型問法，但仍可能偏向森林的分組方式。
- 評測量的是檢索，不是最後回答的正確性。
- 提供的是法規資訊，不是個案的法律意見。

## 背景

方法來自我在 MayoHR 開發的勞基法問答 agent。這個 repo 是只用公開法條重新實作的版本，不含任何公司內部資料。

## 目錄

```
agent/        LangGraph agent：圖、節點、工具、系統提示、模型切換
rag/          條文載入、引用圖、森林、embedding、索引、檢索
evaluation/   評測題目與比較程式
data/         條文與 forest.json
docs/         森林審閱清單
scripts/      資料轉換、提出森林初稿、補上樹的形狀、匯出審閱清單、終端機問答
tests/        測試
```
