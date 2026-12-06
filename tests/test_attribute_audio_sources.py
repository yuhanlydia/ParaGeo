"""Native source-acquisition contracts; authored but not executed in cloud."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / 'src'), str(PROJECT / 'scripts')]
from attribute_audio_sources import source_rows
from speech_negotiation_kv.rebuttal_identity import file_sha256, seal_record


class SourceAcquisitionTests(unittest.TestCase):
    def fixture(self, root):
        planned, generations, decoded, asr = [], [], [], []
        for i in range(20):
            item = {'item_id': f's{i}::source::N', 'content_id': f's{i}',
                    'target_text': f'Intended words for fixed source {i}', 'arm': 'N', 'repeat': 1}
            gen = seal_record({**item, 'runtime_lock_sha256': 'runtime', 'status': 'complete',
                               'audio_token_ids': [i], 'raw_token_ids': [152353 + i]})
            wav_path = root / f'source_{i}.wav'
            wav_path.write_bytes(f'unique fixture {i}'.encode())
            wav = {**gen, 'wav_path': str(wav_path.resolve()), 'audio_sha256': file_sha256(wav_path),
                   'measurement_stage': 'decode'}
            transcript = {**wav, 'measurement_stage': 'asr', 'asr': {
                'transcript_raw': f'Actual spoken source words {i}', 'empty_transcript': False,
                'normalized_wer': {'wer': 1.5}}}
            planned.append(item)
            generations.append(gen)
            decoded.append(wav)
            asr.append(transcript)
        for stage, rows in [('generation', generations), ('decoded', decoded), ('asr', asr)]:
            (root / stage).mkdir()
            (root / stage / 'records.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
        return {'items': planned}, asr

    def test_actual_reference_retained_without_intended_text_wer_screen(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prep, _ = self.fixture(root)
            rows = source_rows(root, prep, 'runtime')
            self.assertEqual(len(rows), 20)
            self.assertEqual(rows[0][-1], 'Actual spoken source words 0')
            self.assertNotEqual(rows[0][-1], prep['items'][0]['target_text'])

    def test_missing_source_cannot_be_silently_replaced_or_dropped(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prep, asr = self.fixture(root)
            (root / 'asr/records.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in asr[:-1]))
            with self.assertRaisesRegex(ValueError, 'All 20'):
                source_rows(root, prep, 'runtime')

    def test_empty_actual_transcript_stops_without_substituting_intended_words(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prep, asr = self.fixture(root)
            asr[0]['asr']['transcript_raw'] = ''
            asr[0]['asr']['empty_transcript'] = True
            (root / 'asr/records.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in asr))
            with self.assertRaisesRegex(ValueError, 'Missing source transcript'):
                source_rows(root, prep, 'runtime')


if __name__ == '__main__':
    unittest.main()
