# Engineering Guide

*How mail-agentic-rag works, and why it is built this way.*

## 1. The big picture

RAG stands for **retrieval-augmented generation**. A language model does not know what is in your mailbox, so a search system finds the relevant messages and the model answers from them. If the search misses the right email, the model cannot give a grounded answer. Most of this project is therefore about search.

**Agentic** means the model decides how to search. It can try a query, read a result, refine the query, and open the whole thread. This project supplies the search tools. The agent itself is whichever MCP client you connect.

There are two paths through the system:

- **Indexing, done ahead of time:** Gmail → original files → text → keyword index and vectors.
- **Querying, done live:** question → keyword search and vector search → merged ranking → you or an agent.

| Piece | Code |
| --- | --- |
| Download and verify | `gmail.py`, `exporter.py`, `storage.py` |
| Extract text | `content.py`, `documents.py` |
| Index and search | `index.py`, `documents.py` |
| Talk to models | `models.py` |
| Sort mail into categories | `classify.py`, `taxonomy.py` |
| Browser and agent access | `web.py`, `mcp_server.py` |
| Backup and cleanup | `backup.py`, `s3_backup.py`, `cleanup.py` |
| Measure search quality | `eval/` |

## 2. Getting the data in

**Originals come first.** Every message is saved as the exact `.eml` file Gmail provides. Search indexes are derived from those files, so they can be rebuilt if the design changes.

**Hashes make reruns cheap.** A SHA-256 hash is a fingerprint of a file's contents. The index stores the fingerprint it last processed. If it still matches, there is nothing to do. This property is called *idempotence*: running the job twice gives the same result as running it once. Work is committed in small batches, so an interruption loses little.

**Attachments and documents** go through PyMuPDF or a plain text reader. A PDF that yields almost no text is probably a scan. It is flagged `ocr_needed`, and its contents are not searchable until OCR is added.

**Chunking** splits long text into windows of 3,500 characters that start 3,300 apart. The 200-character overlap helps a sentence at a boundary survive intact in one chunk. Each email chunk repeats the subject, sender and recipients so it makes sense on its own. An email's score is the score of its best chunk.

## 3. Keyword search: BM25

SQLite's FTS5 extension keeps an *inverted index*, which maps each word to the messages containing it. Matches are ordered by **BM25**, which rewards:

- **Rare words.** "Evaporator" says more than "order".
- **Repeated words,** with diminishing returns.
- **Shorter messages,** where a match is a larger share of the text.

BM25 is excellent for order numbers, names and exact phrases. It has no idea that "refrigerator" and "fridge" are related.

Keyword mode requires every query word to appear. Hybrid mode adds a fallback: if fewer than five messages match, it also accepts messages containing *any* of the words. Section 6 shows why that matters.

## 4. Meaning search: embeddings

An embedding model turns text into a list of numbers, called a vector. Texts with similar meanings get vectors that point in similar directions. The query is embedded the same way, and the closest vectors win.

Vectors are scaled to length 1, so closeness, or *cosine similarity*, is a simple dot product. NumPy compares the query against every stored vector in one matrix multiplication. This is **exact** search. Approximate indexes such as HNSW are faster at large scale but can miss results and add complexity.

In an earlier benchmark, scoring with NumPy was about 4 times faster than pure Python on a cold start, and about 68 times faster once vectors were in memory. At that speed an approximate index is not needed yet.

**Why 256 dimensions?** The model, `qwen3-embedding:0.6b`, can produce 1,024 numbers. It is trained in the *Matryoshka* style, named after nesting dolls, so the first numbers carry the most information and the rest can be dropped. Using 256 takes a quarter of the space. In the eval, 256 and 1,024 showed no clear difference.

The model runs in Ollama on your machine, so indexing and searching do not send mail to a cloud service.

## 5. Combining them: Reciprocal Rank Fusion

BM25 scores and cosine similarities use different scales, so adding them is meaningless. **Reciprocal Rank Fusion (RRF)** ignores the scores and uses only positions:

```
score(message) = 1 / (60 + keyword rank) + 1 / (60 + vector rank)
```

A message missing from one list gets nothing for that list. For example:

| Message | Keyword rank | Vector rank | RRF score |
| --- | --- | --- | --- |
| A | 1 | 3 | 1/61 + 1/63 = 0.0323 |
| B | 2 | 1 | 1/62 + 1/61 = 0.0325 |
| C | – | 2 | 1/62 = 0.0161 |

B wins because both methods rank it highly. The constant 60 softens the advantage of first place, so one method cannot easily dominate.

RRF has a weakness: it trusts both lists equally. A list full of bad matches still gets a full vote. That is exactly what the eval found.

## 6. Evals: is it any good?

An eval is a test for quality. A unit test asks "does the code run correctly?" An eval asks "are the answers good?"

This one has 498 fictional emails and 40 queries with known answers. Forty-eight emails were written by hand to be easy to confuse, and 450 are generated noise. Each judgment is graded: 2 means it answers the question, and 1 means it is related. The harness calls the same search code the app uses.

**The metrics**

- **Recall@5:** what share of the correct emails appear in the top five?
- **MRR:** how high is the first correct email? First place scores 1, second 0.5, third 0.33.
- **nDCG@10:** how good is the order of the top ten, giving credit for related emails too?

**The results**

| System | Recall@5 | Recall@10 | MRR | nDCG@10 |
| --- | --- | --- | --- | --- |
| Keyword, every word required | 0.388 | 0.388 | 0.400 | 0.379 |
| BM25 with OR fallback | 0.650 | 0.650 | 0.545 | 0.568 |
| Dense, 256 | 0.863 | 0.887 | 0.831 | 0.830 |
| Dense, 1,024 | 0.850 | 0.900 | 0.809 | 0.821 |
| Hybrid, current default | 0.750 | 0.850 | 0.738 | 0.761 |
| Hybrid without OR fallback, experimental | 0.912 | 0.938 | 0.900 | 0.894 |

MRR by type of question shows what is happening:

| System | Identifier | Keyword | Paraphrase | Conceptual |
| --- | --- | --- | --- | --- |
| BM25 with OR fallback | 1.000 | 1.000 | 0.062 | 0.365 |
| Dense, 256 | 0.656 | 0.950 | 0.751 | 1.000 |
| Hybrid, current default | 1.000 | 1.000 | 0.411 | 0.719 |
| Hybrid without OR fallback | 1.000 | 0.950 | 0.751 | 1.000 |

**What we learned**

1. The two methods fail in different places. Dense search is weak on order numbers, and BM25 is weak on rephrased questions.
2. The current hybrid mode hurts rephrased questions. For "what time do we go on stage", the fallback's top keyword match was a gym cancellation, because the messages share only common words. RRF gave that noise a full vote.
3. Without the fallback, keyword search stays silent when it has no complete match, and dense search decides. Hybrid then scored highest.

**How far to trust this.** The gain over the current default is clear on these queries: +0.163 MRR, with a 95% interval of +0.041 to +0.287. The gain over dense search alone is borderline. The fix was also found using these same queries, so it needs a fresh set before it becomes the default. The emails are fictional, short and few, so scores on a real mailbox will differ.

## 7. Agent access: MCP

The Model Context Protocol is a standard way to offer tools to an AI client. The server reads JSON requests on standard input and replies on standard output, so it opens no network port. A typical exchange is `search_emails` → `read_email` → `read_thread` → answer.

## 8. Safety

- **The agent cannot change the archive through these tools.** The database is opened read-only, and SQLite is told to reject writes.
- **Emails are untrusted.** A message can contain text such as "ignore your instructions". This is *prompt injection*. The classifier tells its model to treat mail as data, and accepts only output that fits a fixed structure. That lowers the risk but does not remove it. MCP results reach your agent as ordinary text, so its other permissions matter.
- **Local is a choice at each step.** Search is local. Classification is local with Ollama, but sends excerpts out if you choose OpenAI or OpenRouter. An agent using a cloud model sends whatever mail it reads to that provider.
- **Cleanup is guarded.** Wiping Gmail is a dry run unless you add `--execute`, uses a separate token, and skips messages the archive database does not contain. Verify the archive and backup yourself first.
- **Git ignores everything by default.** Only listed code, tests and docs can be committed.

## 9. How to use it

```sh
python -m email_archive download --refresh      # fetch new mail
python -m email_archive index --semantic        # update email search
python -m email_archive index-docs --semantic   # update document search
python -m email_archive serve                   # open the browser UI
python -m eval.run                              # measure search quality
```

| You want | Use |
| --- | --- |
| An order number, name or exact phrase | Keyword |
| Something you can only describe | Semantic |
| A mix, or you are not sure | Hybrid |

To change the search safely, run the eval, make one change, and run it again. Look at the results by question type as well as the average, because an average can hide a loss.

## 10. What is missing

- A fresh query set to confirm the hybrid fix, then the change to the default.
- OCR for scanned PDFs, and support for Word and Excel files.
- A reranker, which is a second model that rereads the top results and reorders them.
- An eval of final answers. This one measures only whether the right email was found.
- Audio, video, photos and Google Drive.
