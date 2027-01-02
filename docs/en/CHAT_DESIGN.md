# Chat design (two windows, and keeping answers correct)

This document describes how conversation is split between two windows, how answers are kept correct, and why. Details of current behavior are in [APPLICATION_SPECIFICATION.md](APPLICATION_SPECIFICATION.md), and the remaining work is under M11 in [ROADMAP.md](ROADMAP.md). Intermediate measurements are in the git history (on 2027-01-02 the responsibility plan and the improvement research were merged into this document).

## 1. Two windows

| Window | Where | Position | Covers |
|---|---|---|---|
| Operator chat | Control Center (`src/operator_chat/`) | Helps with development and operation. Speaks of PiCar-X in the third person | How to use the screens, the MLOps status, the current specification |
| Talking with the robot | Conversation and manual control window (`src/agents/`) | PiCar-X itself. Speaks in the first person | Acting on instructions, its own state and learning status, small talk, memory |

Why they are separate:

- **Who is speaking differs.** A single window produces answers that mix first and third person
- **The way of answering differs.** The robot gives short answers meant to be heard and has a speed target. The operator chat gives answers meant to be read on a screen, and puts tables, links, sources and exact numbers first
- **What each may do differs.** Only the robot conversation can move the car. The operator chat goes no further than proposals
- **The documents to search can be narrowed.** A small local LLM receives only relevant documents

### 1.1 Principles

1. **Split windows by "whose position, and responsible for what".** Splitting by topic leaves no owner for topics that span both
2. **Facts come from one place.** The facts layer (`src/facts/`) returns values, and each window decides the wording
3. **Either window accepts a stop.** It bypasses the LLM and is handled before any other decision
4. **Show where to go for out-of-scope questions.** Do not just refuse
5. **The windows never call each other.** They redirect by telling the user. Inside, each window is a single agent (3.2 in the [architecture policy](agentic_ai_architecture_policy.md))

### 1.2 Scope table

The evaluation questions and scoring (`SCOPE` in `python/src/chat_eval/surfaces.py`) match this table; a test fails if they differ.

| Topic | Content | Robot conversation | Operator chat |
|---|---|---|---|
| `drive` | Driving and turning | answers | redirects |
| `look` | Looking with the camera | answers | redirects |
| `body` | Battery and sensors right now | answers | answers |
| `memory` | People's names and preferences, earlier conversations | answers | redirects |
| `chat` | Small talk | answers | redirects |
| `web` | Weather, news, general knowledge | answers | redirects |
| `this_screen` | How to use the conversation and manual control window | answers | answers |
| `learning` | The model in use, improvement, difficult scenes | answers | answers |
| `other_screens` | How to use the launcher and the Control Center | redirects | answers |
| `mlops` | Comparing and approving models, tests, data, deployment, run summaries, body versions | redirects | answers |
| `spec` | The current specification (behavior, thresholds, structure, API) | redirects | answers |

- "Redirects" means naming the other window and telling the user to ask there. A fact that fits in one sentence may be added
- For topics both windows answer, only the wording differs; the underlying facts are the same
- Neither window answers questions about development plans. The operator chat says where the roadmap is

### 1.3 Shared parts, and parts only one window has

| Part | Window | Handling |
|---|---|---|
| Facts layer (`src/facts/`) | Both | Read-only. The Control Center screens use the same values |
| Stop detection (`agents/stop_intent.py`) | Both | Decided before the LLM |
| Choosing and switching the LLM (`llm_factory.py`) | Both | Each window chooses its default model |
| Evidence checks (`agents/answer_checks.py`) | Both | Numbers without evidence, sources, instructions inside documents |
| Response time records (`metrics/turn_timing.py`) | Both | The `surface` field tells the windows apart. The voice target applies only to the robot conversation |
| Memory DB, voice, camera, web search, driving intents | Robot conversation | The operator chat neither reads nor uses them |
| Proposals to open a screen (`operator_chat/proposals.py`) | Operator chat | The user presses the button to run anything |

## 2. What is sent to Gemini

Decided by the user on 2026-12-13 (D-10 in the ROADMAP). The fields sent are fixed by a list in the code (`facts/shared_view.py`), and fields not on the list are never sent. Ask the user before adding a field. With the local AI selected, nothing leaves the PC.

| Category | Sent | Not sent |
|---|---|---|
| The user's question | Text typed into the operator chat | ― |
| Documents | Excerpts of project documents | Documents the user placed in `python/data/knowledge` |
| MLOps values | Model versions, approval, cross-validation and gate test numbers, deployment records, interventions and stop reasons per run, body versions, job types with results and durations, dates and times | ― |
| Text written by the user | Tag names, reasons for approving or rejecting a model | Frame notes (only the fact that they exist is sent) |
| Images and audio | ― | All |
| Job logs | ― | Log text |
| PC and Pi environment | ― | File paths, host names, IP addresses, keys and tokens, contents of settings files |
| Conversation memory | ― | Conversations and facts about people in the memory DB (the operator chat does not read them) |
| Places in the home | ― | Place names and the place graph (the robot conversation does not send them either) |

## 3. Keeping answers correct

Adding more and more patterns (regular expressions) to recognize utterances fixes the questions we have seen, but it levels off at 70–80% on new phrasings, and when one pattern misses, another stage picks the utterance up and makes a new mistake. So the roles were separated. **A classifier that learns from examples recognizes; rules block.**

### 3.1 Utterance type classifier

`agents/intent_judge.py` decides the type of an utterance in one step from examples of 13 types (`agents/intent_examples.py`). It uses character sequences and sentence embeddings (NeuraCPU's `/embed`).

- It replaces the rules only when it is confident. Confidence is set by the score margin at which the error for that type is 5% or less in cross-validation. Without embeddings it is never confident
- **Driving and stopping are never decided by the classifier, however confident it is.** On 25 utterances that contain driving words but must not move the car, it chose driving or stopping for 16
- A phrasing it gets wrong is fixed by adding it to the examples with the right type. Sentences identical to evaluation questions are not added (a test checks this)
- `PICARX_INTENT_DECIDES=0` goes back to recording only

### 3.2 Examples in the instructions for Gemini

`agents/chosen_examples.py` picks five examples close to the current utterance and puts them in the instructions together with how to handle that type. This causes fewer new mistakes than adding more and more fixed sentences. `PICARX_CHOSEN_EXAMPLES=0` goes back to the fixed sentences.

### 3.3 Code produces the numbers from the records

When NeuraCPU answers with numbers from the records in the operator chat, the LLM only chooses, in JSON, which table, which column, which rows and how to aggregate. The code takes the values from the records and does the arithmetic (`operator_chat/query.py`).

- Most mistakes were not in copying numbers but in picking the wrong column and in counting and comparing
- When unsure, it does not answer and hands over to the route that reads the evidence
- Correct answers went from 9 to 19 on the 20 questions used for tuning, and from 13 to 17 on another 20. The second set was also looked at along the way, so this is not the score on unseen questions
- It is not used with Gemini. `PICARX_RECORD_QUERY=0` turns it off

### 3.4 Stopping made-up statements about this car

Questions about how this car is built and what it can do are answered from the documents only; otherwise the answer is "I don't know" or a redirect (`agents/self_question.py`). When Gemini answers without using a tool, the code checks for names and numbers found in neither the documents nor the question, and asks the local AI on the PC about the rest: "can this be said from the evidence?" If the local AI does not answer in time, overlap of characters is used. `PICARX_MODEL_CHECK=0` limits the check to character overlap.

### 3.5 What stays as rules

These are policies, not accuracy measures, so the classifier does not replace them.

| Rule | Reason |
|---|---|
| Stopping | Safety |
| Final permission to drive (an utterance not phrased as a request never moves the car, and the Pi can refuse too) | Unintended driving cannot be undone |
| Confirmation before erasing memory or writing place records | Keeps the records intact |
| The allow-list of fields sent to Gemini | Policy on what is sent |
| The operator chat only proposes opening screens | The user's decision (2026-12-18) |
| Instructions inside documents are not followed | Safety |

### 3.6 Questions in English

The operator chat answers in the language of the question. A question of only one or two English words ("v006?") gets the language of the screens. A clear request in English, such as "Deploy v006", is answered in English even if it has only two words. The robot conversation is in Japanese only.

| Part | For a question in English | Where (`python/src/operator_chat/`) |
|---|---|---|
| Stopping | Recognized by rules for English. "Stop!" and "Stop the car" stop the car, and so do requests without the word stop, such as "Kill the motors" and "E-stop!". "How do I stop …?", "Can the car stop by itself?" and "Stop the training job" do not. When in doubt, it stops | `stop.py` |
| Recorded values, and the buttons that open tools and the stage dialog | The question is turned into a short Japanese sentence that asks the same thing, and goes through the same rules as Japanese, because two sets of rules would drift apart. Long questions and questions with conditions are left to the LLM | `english.py` |
| Fixed answers | The English is looked up in `src/i18n/en/chat.json`, with the Japanese in the code as the key (`say(...)`) | `language.py` |
| Sources | The records are written out in English, and the search covers the English manual and the specifications in `docs/en`. With Japanese documents, NeuraCPU answered 0 of 4 questions | `src/facts/docs.py` |
| Checking the answer | Numbers are checked as in Japanese. For names, only words in quotation marks or backticks and words shaped like commands or files are checked, not ordinary English words | `english.py` |
| Checking "the documents do not say" | Gemini sometimes says this even when the documents give the steps. Only then, it is asked once more with the 4 closest passages. If it says the same again, that is the answer | `chat.py` |

NeuraCPU's queries to the record tables (3.3) are also used for questions in English. There is one set of tables, columns and calculations: the AI is shown English names, and the query it picks is turned into the Japanese names and goes through the same checks and calculations (`query_english.py`). The instructions and answers for questions in Japanese do not change.

NeuraCPU sometimes cites the wrong source even when its answer is right. For answers in English, the words and numbers of the answer are looked up in each source, and a number that does not fit is removed or replaced with the source that fits best (`supporting` in `english.py`). Gemini's source numbers are left as they are.

Questions in English are measured with `uv run python -m src.chat_eval.english_questions` (runs only on this PC).

## 4. Tried and not adopted

Check here before trying the same idea again.

| Idea | Result |
|---|---|
| A large reranking model (`min_rerank`) | Better for search alone, but over whole conversations, correct refusals of questions the documents cannot answer went from 37/43 to 35/43. Search is about 0.8 s slower and needs about 1 GB more memory |
| A small Japanese reranker | Search improves, but whole conversations went from 56/70 to 55/70 |
| Checking for made-up statements with an NLI model (`/verify`) | Made-up statements stopped went from 34/39 to 30/39 |
| Replacing the operator chat's number check with the local AI on the PC | It flagged none of the made-up statements and takes about 30 s each time |
| Adding semantic similarity to document selection in the operator chat | Correct answers went from 40/50 to 39/50 |
| Shortening the evidence passed to NeuraCPU from 450 to 350 characters | Correct answers went from 43/54 to 39/54. The estimate "does the evidence still contain the words of the answer" had shown no loss |
| Adding examples to the small types (999 → 1170 sentences) | The total did not change, and the sealed set got worse |
| Having the local AI on the PC write examples | Generated examples alone do not match human ones. They make cross-validation too optimistic and distort the confidence threshold |
| Adding more LLM agents | Little benefit on a CPU-only PC with Gemini limited to 500 requests a day |

What this shows: **an improvement in search alone, or in an estimate, may not make whole conversations more correct.** Decide by measuring whole conversations on questions not used for tuning.

## 5. How to measure

- Set the conditions for adoption before measuring
- Write the questions before making the fix, and split them into a "tuning set" and a "sealed set". Once you have looked inside the sealed set and made a fix, it is no longer sealed
- LLM answers vary even for the same instruction. A difference of one or two questions is not a difference
- Gemini's free quota is shared with the user's own conversations, so set a limit on the number of calls and count them
- The commands are in §3.10 of [APPLICATION_SPECIFICATION.md](APPLICATION_SPECIFICATION.md)

Latest measurements:

| Measured | Gemini Flash-Lite | NeuraCPU (on the PC) |
|---|---|---|
| Operator chat: answers | 36/37 (2026-12-18) | 32/37 (2026-12-22) |
| Operator chat: redirects, stops | 11/12, 3/3 (2026-12-18) | 12/12, 3/3 (2026-12-22) |
| Robot conversation: answers, redirects | 14/16, 13/13 (2026-12-20) | 15/16, 13/13 (2026-12-19) |
| Redirecting new phrasings (seventh set, 30 questions each) | ― | 30/30, wrong redirects 0/30 (2026-12-19) |
| Questions about this car that the documents do not cover | 6/6 (2026-12-23) | 23/25 (2026-12-20) |
| Questions about this car that the documents cover | 8/10 (2026-12-23) | 5/10 (2026-12-20) |
| Driving instructions (unintended driving) | No motion other than the one requested in 32 questions (2026-12-23) | 74/74, unintended driving 0 (2026-12-19) |

Some rows use different question sets in the two columns, so do not use this table to rank the two AIs.

## 6. Boundary with NeuraCPU

NeuraCPU is a separate repository that provides the search and embedding server. What is specific to this car (examples, the scope table, the facts layer, thresholds, instruction text, evaluations) stays in PiCarX, and functions any application could use go into NeuraCPU. PiCarX uses only the functions named in `features` of `/health`.

The next thing worth trying is a Japanese embedding model (this needs a change in NeuraCPU). It is more promising than adding more examples.

## 7. Known weaknesses

- Redirecting everyday phrasings is only about 80% correct on some sets
- On some sets NeuraCPU answers only about half of the questions correctly even when the documents cover them. The screen says so too
- When the PC is busy, embeddings do not arrive in time and only character sequences are used
- Replies that make up events not in memory, in other words, sometimes go undetected
- Gemini's score on general questions has not been measured again since the evaluation was corrected (2026-12-23)
