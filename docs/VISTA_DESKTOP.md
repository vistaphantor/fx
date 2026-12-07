# VistaAI FX Workbench for Windows

## Install and open from the desktop

1. Install [Python 3.11 or newer for Windows](https://www.python.org/downloads/windows/) with Tcl/Tk if it is not already installed.
2. Download and extract the Workbench ZIP, or use a checkout containing this app. Double-click **Install VistaAI FX.cmd** inside the extracted folder. It creates a per-user app and Python environment under `%LOCALAPPDATA%\VistaAI-FX`, adds **VistaAI FX** to the Windows desktop, and opens the app. No administrator rights, broker login, network request, or command to type is needed for this basic install. Do not run it from inside the compressed folder.
3. Open the desktop shortcut next time. Double-click **Install Local Model Runtime.cmd** only if you want local model chat. It asks first, then installs CPU PyTorch from its official index in the app's private environment. The bot and log tools do not need PyTorch.

## What to try first

| Workspace | First use | What it does **not** do |
| --- | --- | --- |
| **Bot & journal** | Run the local sample, open your bot's **paper-only** JSONL journal, or choose a historical candle CSV to run the FX strategy rules on a closed-bar snapshot. | No broker login or orders. The sample is synthetic; strategy snapshots are decisions, not fills. Gross-only journal prices are never shown as net profit. |
| **Model & tools** | Choose the model folder, then ask a question. Try `/bot` or `/logs` for a deterministic read-only report even before loading a model. Enable model tool calls to inspect a model-proposed choice. | The app cannot run shell commands, place trades, or change risk. An invalid tool proposal is visible and is never executed. |
| **Bot log analysis** | Open a local `.log`, `.txt`, or text JSONL, filter by severity and text, select a line, or choose **Ask VistaAI about these logs**. | It reads a bounded recent tail, not the whole file, and does not modify the original or run a terminal. It identifies matching evidence, not a proven root cause. |

### Model formats

- Pick the contents of a trusted **completed 2M dialogue output** directory, not its ZIP. It should contain `tokenizer.json` and `validation_best.pt` (preferred) or `latest.pt` from the **same run**. The app checks the architecture and deserializes tensor-only weights on CPU. In this format there is no manifest binding the tokenizer, so you must keep the matching files together.
- Or supply an exported Vista v4 bundle folder with `manifest.json`, `tokenizer.json`, and `model.pt`. A compatible future larger Vista model can use the same interface; no 400M checkpoint is included.
- The 2M context is only 192 tokens. Use short prompts and treat it as a learning-pipeline check, not a reliable tool caller or market analyst. The deterministic reports remain available if the model is unable to follow the tool protocol.

### Historical candle analysis

Use a local CSV with these columns: `timestamp,timeframe,symbol,open,high,low,close,volume`. Timestamps are timezone-aware candle **opening** times, e.g. `2026-12-07T06:15:00Z`. Use one broker symbol and the required D1, H4, H1, M30, M15, M10 and M5 series. The analysis ignores bars not closed by its evaluation cutoff. No spreads, fills, or profit are inferred. This is a strategy-decision inspector, not the after-cost benchmark described in the [architecture audit](VISTAAI_FX_ARCHITECTURE_AUDIT.md).

## Boundaries and data flow

- The UI calls separate bot, log and local-model adapters. Only the person using the GUI can choose a log, journal, model folder, or historical input CSV. The two model tools get **no arguments** and only return bounded evidence from those already-chosen sources.
- Tool trace records **request → routing → tool proposal → validation → execution → result → reply**. It records application events and measured evidence, not the model's private reasoning. Logs are processed on this computer and common credential patterns are masked, but no scrubber catches every secret. Review exported traces before sharing them.
- Model interpretation is displayed separately from observed evidence. The app does not infer a live connection, trading profitability, or factual accuracy from a demo, chat response, or successful tool call.
- [PyTorch CPU installation](https://pytorch.org/get-started/locally/) is optional and separate. The Windows workflow verifies installer copying, desktop shortcut creation, and starting the installed Tk application without connecting a broker.

## Repository checks

`python vista_desktop.py --headless-smoke` checks controller wiring without a display or PyTorch. On Windows or a Linux machine with Tk and a running display, `python vista_desktop.py --smoke` opens and briefly exits the UI. Run `python -m pytest -q tests/test_desktop*.py` for offline tests.

## Install from Git and update on pull

In your Windows clone of `vistaphantor/fx`, pull the latest `main` and double-click **Enable VistaAI Git Pull Install.cmd** once. This installs the app and opens it, and enables Git hooks for this checkout only. Subsequent successful pulls that advance local `main` to official `origin/main` automatically update the installed app and shortcut. A pull with nothing to update does not reinstall, and an already-open app is not restarted.

This is opt-in: [Git repository hooks](https://git-scm.com/docs/githooks) are local configuration, so a new clone cannot silently enable them. Existing hooks and customized hook directories are left alone. The updater only extracts app files from the official tracked revision and leaves the previous version installed. It does not copy local credentials, logs or model files, and does not switch on live trading. To stop automatic updates, double-click **Disable VistaAI Git Pull Install.cmd**; the app and your data stay in place.


### Paper release evidence

Open **Release evidence** and choose **Try synthetic correction** to see the cutoff rule without a model. A source row published after the cutoff is invisible to the reader; a superseded or unverified row never supplies the answer. More than one eligible row is a conflict, even if the figures match. A rejected snapshot clears the previous result. You can also type **/figures** in Model & tools without loading any weights.

Use **Open evidence JSON** only for a snapshot made by a trusted upstream release process. This app applies the cutoff and eligibility rules to that file's attestations; it does not independently authenticate the issuer, reclassify corrections, fetch a live release, or start a market or broker connection. Example data below is synthetic:

```json
{
  "schema": "vista.release-evidence.v1",
  "field": "headline",
  "as_of": "2025-01-15T13:31:00Z",
  "records": {
    "A": {
      "field": "headline",
      "status": "live",
      "value": "+0.4%",
      "verified": true,
      "source_id": "SYNTHETIC-release",
      "available_at": "2025-01-15T13:30:00Z"
    }
  }
}
```

The snapshot can contain rows A through D for `headline`, `core`, `jobs`, or `wages`; values are explicit signed percentages. Use offset-aware timestamps. The figure is rendered by rules and never rewritten by VistaAI, even when a model requested the report. There is no live trading, price prediction, or model deployment in this route.
