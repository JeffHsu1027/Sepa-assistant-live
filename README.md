# SEPA 選股助理：即時 AI 問答版（Gradio）

成大資工「生成式 AI」課程期末專題。**學術專題、非投資建議。**

- 主網站（免費靜態網頁）：https://huggingface.co/spaces/JeffHsu1027/sepa-stock-assistant
- 這個 repo 只放即時問答版的網頁程式，部署在 Render 免費方案；資料在啟動時從主網站讀取。
- 不含任何資料、筆記或金鑰。

## Render 設定

- Build Command：`pip install -r requirements.txt`
- Start Command：`python app.py`
- 環境變數：`SITE_URL=https://jeffhsu1027-sepa-stock-assistant.static.hf.space`、`GROQ_API_KEY=<你的金鑰>`
