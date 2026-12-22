# Books CLI

**Read your books with an AI that has actually read them.**

Point this at your Calibre library and connect it to Claude (or any app that supports MCP). Then talk about your
books: ask what an author really argued, put two of them in the same room, or chase one idea across your whole shelf.
The answers come from *your* copies, with a citation for every claim, down to the exact passage.

> *"What does Munger say about Coca-Cola in his talks?"*
>
> *"How would Donella Meadows explain what Carlota Perez says about bubbles?"*
>
> *"I just finished chapter 4. Argue against it, using the other books I own."*

Each citation looks like this, and opens the real text behind it:

```
Munger, Poor Charlie's Almanack, "Practical Thought About Practical Thought?" [poor-charlies-almanack:019:004]
```

## Why I built it

I wanted an AI to read my books *with* me, and to discuss them in detail. A general chatbot knows famous books second-hand:
it can give you the gist, but it can't show you the page, and sometimes it makes up the quote. If something like this
had existed, I'd have used it instead of building it.

So this gives the agent what a good reading partner needs:

- **The real text.** Quotes come from the passage itself, never from a summary or the model's memory.
- **A way to find things.** Search works by keyword *and* by meaning, so you don't need to remember the book's exact words.
- **More than one language.** Ask in Portuguese and find the passage in an English book, or the other way around.
- **A map.** Chapter summaries and a concept map show where an idea appears in other books, including ones you
  wouldn't have thought to open.
- **Eyes for charts.** Figures and tables are written out as data, so they can be searched and discussed too.
- **Honesty.** The agent is told to cite every claim, and to say so when your library doesn't cover something.

It runs on your computer, with your books and your own API key. There's no service to sign up for.

## Get started

You need [uv](https://docs.astral.sh/uv/) (it installs Python and everything else), [Calibre](https://calibre-ebook.com)
with a library of **DRM-free** books, and a [Gemini API key](https://aistudio.google.com/apikey) to build and search your library.

**1. Download it**

```bash
git clone https://github.com/m4rcoshdc/books-cli.git
cd books-cli
uv sync
```

**2. Add your Calibre library.** Copy the whole library folder (the one with `metadata.db` in it) into this folder and
name it `books`. Or leave it where it is and set `BOOKS_LIBRARY` to its path in `.env` (next step). Your library is only ever read, never changed.

**3. Connect the AI models.** The build uses them to read your books, so this comes first. Copy `.env.example` to `.env`
(git ignores it), create a [Gemini API key](https://aistudio.google.com/apikey) with billing turned on, and paste it in:

```
GEMINI_API_KEY=your-key-here
```

That's enough to run everything. **Want another model to write the summaries?** Add these three lines, here with Claude Haiku:

```
AI_API_KEY=your-anthropic-key
AI_MODEL=claude-haiku-5-5
AI_BASE_URL=https://api.anthropic.com/v1
```

Any provider with an OpenAI-compatible API should work: OpenAI, OpenRouter, a local model through Ollama and so on. The model needs to
be able to see images, because it also reads your books' charts. `.env.example` has the common addresses.

**4. Build your library**

```bash
uv run books build --yes
```

This splits your books into passages, makes them searchable, writes the chapter and book summaries, turns figures into data
and links ideas across books. `--yes` confirms that you're fine with [what it costs](#what-it-costs). To see the price of the
summaries first, run it without `--yes`: it does the search part (about $0.03 per book), shows the price and stops. Run it again
with `--yes` to finish the build.

**5. Connect your AI**

*Claude Desktop:* run `uv run books mcp --config`, then paste the result into **Settings → Developer → Edit Config** and
restart the app. If the file already lists other servers, add only the `"books"` part to them.

*Claude Code:*

```bash
claude mcp add --scope user books -- uv run --project "/full/path/to/books-cli" books mcp
```

*Any other MCP app:* use the command and arguments that `books mcp --config` prints.

Now ask it something about your books.

> Built and tested on Windows 11. macOS and Linux should work but haven't been tested: please open an issue if something breaks.

## What the agent can do

It works the way you would in a library: look at the shelf, find the right book, open the chapter, read the passage.

| Tool | What it does |
|---|---|
| `books` | The shelf: every book with its thesis |
| `book` | One book: summary, main argument, chapter list |
| `chapter` | One chapter: key points linked to passages, concepts, figures |
| `search` | Passages that answer a question, by keyword and meaning |
| `read` | The exact text, with a ready-made citation |
| `related` | Where an idea appears across your books |
| `figure` | What a chart, table or diagram shows, as data (or the image itself) |

There are also three ready-made prompts: `research_topic`, `compare_authors` and `synthesize_book`.

Everything is also a command (`uv run books search "..."`, `uv run books read ID`), so any agent with a terminal can use
it. For Claude Code, `uv run books skill --global` installs a skill that teaches it this workflow through the commands,
as an alternative to MCP.

### See your library as a bookshelf

```bash
uv run books site --serve --open
```

Your books as 3D volumes on a shelf, with spine colours picked from the covers and thickness from the word count. Open
one to see its thesis, what it's good for and which other books it shares ideas with. You can mark what you're reading
and what you've finished.

## What it costs

The code is free. You pay the AI provider directly for what your library uses. At the prices of December 2026:

| | Cost |
|---|---|
| Making books searchable | About $0.03 per book, once |
| Summaries, figure data, concept map | About $0.33 per book, once, with the default model |
| Each search | A tiny fraction of a cent |

These are estimates from my 24 books (about 9,900 passages); long or chart-heavy books cost more. Re-runs only pay for
what changed. With Gemini, summaries cost half as much through the slower batch route: `uv run books enrich submit --kind chapter --yes`
(also `figure` and `book`), then `uv run books enrich collect --wait`.

## Privacy

- **Your books stay in your folder.** `books/`, `data/` (which holds their full text) and `.env` are all ignored by git.
  Never commit or publish them.
- **Building sends text to the AI provider.** Passages go to the Gemini API for search. Chapters and figures go to the model that
  writes the summaries: Gemini too, unless you choose another. **Use a Gemini key with billing turned on:** on the free tier, [Google's terms](https://ai.google.dev/gemini-api/terms)
  let it use what you send to improve its products.
- **Chatting sends passages to your AI app.** Whatever the agent reads goes to the company behind it, like anything
  else you type there.
- **The MCP server is local.** `books mcp` opens no network port: only the app that started it can talk to it. It's read-only.
- This tool doesn't remove DRM. Only use it with books you have the right to use this way.

## How it works

```
Calibre library → chapters → ~400-word passages → search index → summaries and concept map → MCP / command line
```

| Stage | What happens |
|---|---|
| Catalog | Reads Calibre's database |
| Extract | Tries every format you have of a book (EPUB, PDF, MOBI, AZW3) and keeps the one that splits best into chapters |
| Chunk | Cuts ~400-word passages that never cross a chapter. Each gets a stable id, which is its citation |
| Index | One SQLite file: keyword search (FTS5) plus vectors (sqlite-vec), merged with Reciprocal Rank Fusion |
| Enrich | A small, cheap model writes the figure data, chapter cards and book cards |
| Access | The MCP server and the commands are thin layers over the same functions, so they give the same answers |

The small model only *labels and sorts*, so that the strong model you talk to can find things quickly. Its summaries can
be wrong, which is why agents are told to use them for navigation and quote only from `read`.

### Which models it uses

| Job | Model | Can you change it? |
|---|---|---|
| Summaries, chapter and book cards, figure data | Gemini 3.5 Flash-Lite by default | **Yes, use any model you like** |
| Search by meaning | `gemini-embedding-001` | No. It's what makes search [work across languages](#one-library-many-languages) |

The summaries are what make the agent a good reading partner. They tell it what each book argues, which chapter to open and what
a chart shows, and the concept map is built from them.

**A cheap model is enough.** I've run this with two:

- **Claude Haiku 5.5** wrote the cards for all 24 of my books for **$1.96 in total**: 857 figures, 923 chapter cards and 24 book cards.
- **Gemini 3.5 Flash-Lite** is the default now, so that one key does everything. It costs about $0.33 per book.

Other providers haven't been tested yet. Every card is checked before it's saved, and anything a model gets wrong is reported so you can
run the build again.

### One library, many languages

My shelf mixes English and Portuguese, so search has to work across both.

Keyword search can't: it looks for the same words, and a translated idea has different ones. That's the job of the embedding
model. It places passages by what they *mean*, so the same idea lands in nearly the same spot in either language. For example, this
question in Portuguese ("how delays make a system unstable"):

```bash
uv run books search "como atrasos deixam um sistema instável"
```

brings up, as its first result, the passage about delays in the English edition of *Thinking in Systems*. Nothing gets translated along the way.

Google's `gemini-embedding-001` is very good at this. In my tests with English questions about Portuguese passages, search by
meaning put the right passage **first in 4 out of 5**, and in the top 10 every time. Keyword search found 1 of the 5. The newer
`gemini-embedding-2` also got only 1 of 5 into the top 5, which is a big part of why I didn't choose it. Five questions is a
small test, but it matches what I see when I use it.

The model is multilingual, so other languages should work too, but I've only tested English and Portuguese.
Quotes always stay in the book's original language, and the summaries are written in English.

### From PyTorch to Gemini

Search by meaning needs an embedding model, which turns each passage into a list of numbers so that similar ideas land
close together. The first version ran one on my own laptop: [bge-m3](https://huggingface.co/BAAI/bge-m3) on PyTorch. It worked,
and it was fully private. It also meant about 6 GB of downloads and roughly 50 seconds of loading before the first search, or a
server left running to avoid that.

Then I wanted to ask my library things from my phone, and a 2.3 GB model was too much to carry around. I had a frozen set
of 123 test questions, each with a known right passage, so I could measure the switch to Google's `gemini-embedding-001`
instead of guessing:

| Default (hybrid) search, same 123 questions | bge-m3, on my laptop | Gemini |
|---|---|---|
| Right passage is the first result | 67% | **72%** |
| Right passage is in the top 5 | 88% | **91%** |
| Right passage is in the top 10 | 92% | **97%** |
| Questions reworded in everyday language, top 5 (meaning search only) | 80% | **93%** |
| Search from a cold start | ~50 s | **~2 s** |
| Models and PyTorch to download | ~6 GB | **none** |

The biggest gain is on reworded questions, which is how people actually ask about a book they half remember. The trade-off
is real, though: passages now go to Google when you build, where before they never left the laptop.

Newer wasn't automatically better, either. `gemini-embedding-2` scored *lower* than the older model on this library (85% in the top 5), and struggled across languages.

The test questions were written by an AI from the passages themselves, so they're cleaner than real ones. Treat these
numbers as a comparison, not a promise. You can run the same test on your own books:

```bash
uv run books eval questions --yes   # write test questions from your library (cents)
uv run books eval run               # score keyword, meaning and hybrid search
```

[`docs/workflow.html`](docs/workflow.html) is the build log of the original local version, with the decisions behind each stage
and what broke. Download it and open it in a browser.

## Everyday use

**Add a book:** add it in Calibre, copy the library over `books/` again (unless you use `BOOKS_LIBRARY`), then run
`uv run books build --yes`. It skips everything that hasn't changed. Restart your AI app afterwards.

**Fix a wrong title or author:** edit `metadata_overrides.json`, keyed by book id (`uv run books list` shows the ids). The file comes
with fixes for my books; replace its contents with `{}`. Entries for books you don't have are ignored.

**Settings** go in `.env`:

| Setting | Default | |
|---|---|---|
| `GEMINI_API_KEY` | none (required) | Search, and the summaries by default |
| `AI_API_KEY`, `AI_MODEL`, `AI_BASE_URL` | Gemini 3.5 Flash-Lite | Another model for the summaries |
| `BOOKS_LIBRARY` | `./books` | Your Calibre library |
| `BOOKS_DATA` | `./data` | Everything the tool generates; delete it to start over |

Environment variables work too, but MCP apps usually don't pass them on, so `.env` is the safer place.

Run `uv run books --help` for every command.

## Use it from your phone (advanced)

`books mcp` only works on the computer that has your books. To reach them from anywhere, you can host **your own private
copy** on Google Cloud. That's how I use it from my phone. You'll need to be comfortable with Google Cloud, and you're
responsible for its bill and its security.

- `uv sync --extra cloud` installs the extra packages.
- `uv run books publish` uploads your index to **your own private** bucket (`BOOKS_GCS_BUCKET`).
- The [`Dockerfile`](Dockerfile) runs the server on Cloud Run. It needs `BOOKS_GCS_BUCKET`, `BASE_URL`, `ALLOWED_EMAIL`,
  `GOOGLE_OAUTH_CLIENT_ID`, `GOOGLE_OAUTH_CLIENT_SECRET`, `JWT_SIGNING_KEY` and `GEMINI_API_KEY`. Keep the last four in Secret Manager.
- Logins are stored in Firestore, so the project needs a Firestore database.

Only the Google account in `ALLOWED_EMAIL` gets in, and the server won't start if any login setting is missing. Keep it
that way: a public copy would be handing out the full text of your books.

## Limitations

- Scanned PDFs need a text layer. There's no OCR built in.
- Some editions mix sidebars and pull-quotes into the main text, and those get extracted with it.
- It's built for one person's library, not for sharing one between people.

This is a personal project, shared because it might be useful to you. Issues and pull requests are welcome, and I'll
get to them when I can.

## License

[MIT](LICENSE) for the code. It gives no rights to any book you process with it.
