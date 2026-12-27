# Thirty optional recording topics

Aoi's revised direction: when users do not know what to say, let them click for
a random question rather than depend on an unconfigured AI assistant.

The recording page now shows **Give me a topic**. One click displays a question
from a fixed set of 30; **Another topic** excludes the immediately previous
question. **Record without a topic** returns to natural reflection. Questions
follow the speaking language (English/Japanese/Chinese); controls follow the
display language. The selected question is saved with a completed recording,
and guided samples remain separate from natural samples for comparison.

Topics cover ordinary moments, food, hobbies, places, routines, learning and
simple plans. Users may skip any question. Selection makes no network/model
request, needs no API key and consumes no analysis allowance. This feature is
prepared conversation prompts, not a generative assistant or spoken response.

The complete editable three-language catalog is
`aoi_kinabot_app/reflection_topics.py`. Tests cover all 30 entries, nonrepetition,
language switching and returning to free recording.
