# Judges

## Choosing a model

```python
from plumbeval import AnthropicModel, OpenAIModel
from plumbeval.judges import correctness

judge = correctness("openai/gpt-4o-mini")  # provider/model
judge = correctness(OpenAIModel("gpt-4o-mini", temperature=0))
judge = correctness(OpenAIModel("my-model", base_url="http://localhost:8000/v1", api_key="none"))
judge = correctness(AnthropicModel("claude-haiku-5-5"))
```

`litellm/...` accepts any LiteLLM model name. Extra keyword arguments go to the provider's API.
No temperature is set by default, because some models reject the parameter.

Rate limits and network errors are retried by the provider's SDK. A reply that is not a valid
verdict is asked for once more (`max_attempts=2`) and then becomes an error.

Anything with a `name` and a `complete` method works as a model:

```python
from plumbeval import Completion, Usage


class Gateway:
    name = "in-house"

    def complete(self, system, prompt, schema):
        reply = call_my_gateway(system, prompt, schema)  # must return JSON text
        return Completion(reply.text, Usage(1, reply.tokens_in, reply.tokens_out))
```

`complete` is called from several threads at once.

## Writing your own

```python
from plumbeval import Judge

tone = Judge(
    "openai/gpt-4o-mini",
    name="tone",
    instructions="Decide whether the reply suits a customer who has just complained.",
    choices={"empathetic": 1.0, "neutral": 0.5, "dismissive": 0.0},
    inputs=["input", "output"],
    threshold=0.5,
)
```

Named labels work better than a 1 to 10 scale: you can define each one, and people can apply the
same labels when you check the judge.

`samples=3` asks three times and takes the majority, with ties going to the worse label.
`metadata["agreement"]` shows how split the votes were. This costs three times as much.

## Check the judge first

A judge is a model with opinions. Before you gate a release on one, label some cases by hand,
ideally 50 or more with a fair share of bad ones, and compare:

```python
from plumbeval import agreement

result = agreement(
    judge=["correct", "correct", "incorrect", "correct"],
    human=["correct", "incorrect", "incorrect", "correct"],
)
print(result.accuracy, result.kappa, result.confusion)
```

Look at `kappa` rather than accuracy. If 90% of your answers are right, a judge that always says
"correct" is 90% accurate and has a kappa of 0. Repeat the check when you change the model or the
instructions.

## Caching

`cache=VerdictCache("path.db")` stores verdicts in SQLite. The key covers the model, its settings,
the instructions and the case, so any change asks again. The file holds the judge's reasons, which
can quote your data. Keep it out of version control if that matters.

## Cascades

```python
from plumbeval import Cascade, Layer
from plumbeval.judges import correctness
from plumbeval.metrics import normalized_match

check = Cascade(
    [Layer(normalized_match, accept=1.0)],
    final=correctness("openai/gpt-4o-mini"),
)
```

Each `Layer` can `accept` good scores, `reject` bad ones, or both. Anything between moves on, and
`metadata["decided_by"]` names the layer that settled it.

Be careful with fuzzy metrics here. "Your refund was approved" and "Your refund was not approved"
have a token F1 of 0.89, so accepting at 0.85 would wave through the opposite answer.

## Prompt injection

The text being judged may try to grade itself. Judges wrap each field in tags that contain a hash
of the content, which the text cannot predict, and tell the model to treat it as data. This makes
attacks harder, not impossible. Do not let a judge alone decide anything an attacker would profit
from.
