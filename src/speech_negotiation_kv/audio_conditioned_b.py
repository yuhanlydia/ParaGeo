"""Audio-only task construction: never accepts a target transcript."""
from .glm_voice import audio_ids_to_prompt

SYSTEMS={
 'repeat_v1':'Repeat the spoken words in the provided audio. Respond with speech. Preserve the words exactly; do not answer or comment on their meaning. Respond in an interleaved manner, with 13 text tokens followed by 26 audio tokens.',
}


def audio_repeat_prompt(audio_ids,template='repeat_v1'):
    if not audio_ids or any(type(i) is not int or not 0<=i<16384 for i in audio_ids):raise ValueError('Invalid input audio tokens')
    return '<|system|>\n'+SYSTEMS[template]+'<|user|>\n'+audio_ids_to_prompt(audio_ids)+'<|assistant|>streaming_transcription\n'


def assert_audio_input(prompt,prompt_ids,audio_ids,template='repeat_v1'):
    if prompt!=audio_repeat_prompt(audio_ids,template):raise ValueError('Nonuniform or text-contaminated task prompt')
    actual=[i-152353 for i in prompt_ids if 152353<=i<168737]
    if actual!=audio_ids:raise ValueError('Native input audio differs from encoded source waveform')
