# Research scope and module boundaries

The intended system is a single-user German-learning application with Ukrainian instructions, feedback, and explanations. Knowledge units identify a lemma and morphological form; recognition and production are formats of the same unit, not additional knowledge dimensions.

Seven skills are in scope: noun gender, prepositional case, Perfekt auxiliary, Partizip II, non-regular Präteritum, Präsens form, and process-passive auxiliary. Exercise formats are multiple choice and a single contiguous typed-form slot. Dictionary-licensed answers and explicit contextual constraints are authoritative; an absent dictionary form alone is not proof of error.

The intended scheduler maximizes expected retained items within a session time budget, with backlog-aware new/review allocation and repetition limits. Diagnosis projects one answer into unique assessed evidence; incidental grammar is not credited. Corpus retrieval precedes generated contexts, and analyzer, local grammar checker, and an independent model judge form the intended validation cascade. Situation filtering is a thin, unevaluated fixed-tag demo.

The experiments separately address recall prediction, diagnosis, validation selectivity, and simulated scheduling. None establishes human learning efficacy. Personal history coordinates are predictive representations with static unit components and correlated columns, not identified causal effects. ECE is descriptive only; percentile-bootstrap ECE bounds do not license population-calibration claims. The primary paired-user log-loss inference remains the registered analysis. The current implementation includes data acquisition and audit, training/validation recall-model selection and its pre-test freeze, shared strict domain contracts, and durable evidence storage. Storage checkpoints preserve replayable evidence without implementing a diagnosis algorithm or scheduler. Test evaluation, decision classification, deployment model choice and the application remain pending; validation results are not a final comparison, and application integration remains separate.

Module ownership:

| Package | Responsibility | Excluded responsibility |
| --- | --- | --- |
| `delearn.data` | Source bytes, schemas, parsing, audit and provenance | Feature/model selection based on test results |
| `delearn.repro` | Canonical hashes, seeds, environment and immutable evidence | Resource-specific filtering or model logic |
| `delearn.verify` | Independent checks on saved evidence and original input | Silently regenerating missing research results |
| `delearn.knowledge` | Pure float64 predictors, strict model artifacts and causal personal histories | Exercise selection, data downloads or fitting on held-out users |
| `delearn.experiments` | Frozen feature preparation, training/validation selection, development controls and independent fit verification | Test scoring, decision classification or deployment selection |
| `delearn.domain` / `delearn.storage` | Strict contracts, explicit credit policy, durable evidence and replay checkpoints | Hidden model updates or network calls inside answer transactions |
| Future API | Public exercise projection and application services | Exposing answer keys, provider credentials or unvalidated evidence |
| Future LLM client | Portable compatible HTTP boundary | Provider authentication, authoritative answer keys or grading |

Excluded from the core are free composition, translation exercises, unrestricted word-order diagnosis, topic packs, IRT, bandits, and context-specific knowledge states. The application must depend only on a portable compatible endpoint, never account-specific provider adapters.
