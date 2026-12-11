## AI Travel Agent

This Streamlit app researches a destination with SerpAPI, asks Cohere Command to create a day-by-day itinerary, checks daily driving routes, and can export the plan as an `.ics` calendar file.

### Architecture

`travel_agent.py` is the Streamlit entrypoint. Shared app logic is split into `planner_core/`:

| Module | Responsibility |
|---|---|
| `config.py` | App settings, secret loading, and shared text helpers. |
| `quota.py` | Cohere usage tracking, SerpAPI quota lookup, and in-process trip caches. |
| `agents.py` | Researcher, Planner, and Concierge agents plus response parsers. |
| `routing.py` | Stop geocoding, road-route checks, map rendering, and Google Maps links. |
| `calendar_export.py` | iCalendar generation. |

Routing uses public OpenStreetMap Nominatim and OSRM endpoints; no additional API key or package is required. Nominatim is rate-limited and requests are paced/cached. When OSRM is unavailable, the app labels its straight-line-based driving estimate as approximate; it does not present it as a measured road route. Google Maps buttons open a route link and do not call the paid Google Maps API.

### Requirements and alternatives

| Requirement | Why this app uses it | Alternatives and when to choose them |
|---|---|---|
| `streamlit` | Builds the web interface, collects inputs, and provides the download button. | Gradio is another quick Python demo UI; FastAPI is a better fit when you need a backend API rather than a small interactive app. |
| `agno>=2.2.10` | Coordinates the researcher and planner agents, their model calls, and the SerpAPI tool. | LangGraph/LangChain are useful for larger custom workflows; direct provider SDK calls are simpler when you do not need agent/tool orchestration. |
| `cohere` | Cohere's Python SDK, required by Agno's Cohere model adapter. | Use another provider's SDK/model adapter if you want to switch providers; the OpenAI SDK is not needed by this version of `travel_agent.py`. |
| `google-search-results` | SerpAPI's Python client, used by Agno's `SerpApiTools` for web search. | Tavily, Brave Search, or Google Programmable Search are alternatives; choose based on coverage, API terms, and free quota. |
| `icalendar` | Creates the `.ics` calendar download. | The `ics` package is a smaller alternative for basic calendar files; use `icalendar` for broad iCalendar support. |
| `ollama` | Used only by the separate `local_travel_agent.py` example. | Other local model runtimes include llama.cpp and vLLM; use Ollama for a straightforward local setup. It requires the Ollama app/server and a downloaded model. |

The map uses the `pandas` and PyDeck packages included among Streamlit's dependencies; `requirements.txt` does not need additional entries for this feature.

`re`, `datetime`, `textwrap`, and `os` are Python standard-library modules, so they do not belong in `requirements.txt`. `openai` was removed because the Cohere-backed app no longer imports it.

### Install dependencies

From the repository root (the directory containing `requirements.txt`), create and activate a virtual environment, then install the listed dependencies:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Use `-r` to tell pip to install the packages listed in `requirements.txt`. Running `pip install requirements.txt` tries to install a package literally named `requirements.txt`.

### Run the Cohere version locally

1. Create a free Cohere trial API key at [Cohere API keys](https://dashboard.cohere.com/api-keys). Trial API calls are free but rate-limited and are not for production or commercial use.
2. Create a SerpAPI account and get an API key. Its current free plan includes 250 searches per month.
3. For automatic local setup, create `.streamlit/secrets.toml` in the repository root with your keys:

   ```toml
   COHERE_API_KEY = "your-cohere-key"
   SERPAPI_API_KEY = "your-serpapi-key"
   ```

   This file is excluded by `.gitignore`; do not commit real API keys. You can also leave it absent and enter keys in the app's sidebar.
4. Start the app from the repository root:

   ```powershell
   streamlit run travel_agent.py
   ```

The app reads keys from environment variables or `.streamlit/secrets.toml`. Environment variables are useful for deployment.

### Deploy for free with Streamlit Community Cloud

1. Push your fork and these app changes to GitHub. Keep `requirements.txt` beside `travel_agent.py` in the repository root.
2. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub and choose **Create app**.
3. Select your repository and branch. Set the entrypoint to:

   ```text
   travel_agent.py
   ```

4. In **Advanced settings → Secrets**, add your keys as top-level TOML values:

   ```toml
   COHERE_API_KEY = "your-cohere-key"
   SERPAPI_API_KEY = "your-serpapi-key"
   ```

   Do not add these values to a committed file. Streamlit makes top-level secrets available as environment variables, which this app reads.

5. Save and deploy. Community Cloud installs the packages from the app's `requirements.txt`; once the build finishes, open the generated `streamlit.app` URL.

The hosting tier and both APIs have usage/resource limits. Cohere trial keys are intended for non-production evaluation only; check the providers' current terms and quotas before sharing the app or using it commercially. The research agent asks for three search terms, so SerpAPI usage can grow by multiple searches per itinerary.

### Local model option

`local_travel_agent.py` is a separate Ollama-based version. Install and start [Ollama](https://ollama.com/), download the model with `ollama pull llama3.2`, then run:

```powershell
streamlit run local_travel_agent.py
```

This avoids Cohere model API calls, but still uses SerpAPI for web search and needs a machine with Ollama running. The Cohere deployment instructions above are for `travel_agent.py`.
