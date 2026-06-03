# Claude Code Skills — Quick Reference

> 這份文件記錄在此專案使用 Claude Code 時常用的 Skill（斜線指令）。
> 在 Claude Code CLI 中，輸入 `/skill名稱` 來呼叫。

---

## 常用 Skills

### `/run`
**用途**：啟動 app 並觀察是否正常運作。
```
/run
```
等同於 `python app.py`，Claude 會啟動 Gradio 並確認 UI 可以開啟。

---

### `/code-review`
**用途**：審查目前 branch 的 diff，找出 bug 和可改善之處。
```
/code-review           # 中等力度審查
/code-review high      # 較深入審查（可能有較多建議）
/code-review ultra     # 雲端多 agent 深度審查（需 GitHub PR）
/code-review --fix     # 審查後直接修改檔案
/code-review --comment # 審查後把建議貼到 PR 留言
```

---

### `/security-review`
**用途**：審查目前 branch 的安全性問題（API key 外洩、注入攻擊等）。
```
/security-review
```
特別在修改 `app.py`、`utils.py`、`.env` 相關邏輯後使用。

---

### `/simplify`
**用途**：精簡、重構目前修改的程式碼，不改功能只改品質。
```
/simplify
```

---

### `/verify`
**用途**：確認某個功能改動實際上有沒有效果（跑 app 並觀察）。
```
/verify
```

---

### `/claude-api`
**用途**：需要呼叫 Anthropic API / Claude SDK 相關功能時使用。
```
/claude-api
```
例如要把 OpenRouter 換成 Anthropic SDK，或新增 prompt caching 時。

---

## 此專案的開發工作流程

```
1. 啟動 app
   python app.py   （或 make run）
   → 開啟 http://localhost:7860

2. 修改程式碼後，先跑測試
   pytest tests/

3. 審查 diff
   /code-review

4. 確認功能
   /verify

5. 提交
   git add <檔案>
   git commit -m "說明"
   git push origin master
```

---

## 常見 Git 指令（此專案）

```bash
# 查看目前狀態
git status

# 只加特定檔案（推薦，避免意外加到 .env）
git add app/agents.py app/utils.py

# 加所有追蹤中的變更（不含新檔案）
git add -u

# 加所有（包含新檔案，但 .gitignore 的不會加）
git add .

# 第一次 commit + push 流程
git commit -m "Initial commit"
git remote add origin https://github.com/你的帳號/你的repo.git
git push -u origin master
```

---

## 此專案的 .gitignore 重點

| 忽略項目 | 原因 |
|---|---|
| `.env` | API 金鑰，絕對不能上傳 |
| `venv/` `.venv/` | Python 虛擬環境，很大且可重建 |
| `results/` | 自動產生的執行 log |
| `__pycache__/` `*.pyc` | Python 編譯快取 |
| `.claude/settings.local.json` | Claude Code 本機設定，不應跨機器共用 |

---

## 需要注意的 Known Quirks（快速備忘）

- `config.yaml` 的 `llm_model` 才是真正生效的模型，UI 選的沒用
- `sqlserver_db.py`、`neo4j_graphrag.py`、`db_sync.py` 已建好但**尚未接入 app.py**
- `MetaReviewAgent` 不呼叫 LLM，是 hard-coded 邏輯
- `.env` 需要 `OPENROUTER_API_KEY` 才能啟動
