"""Content-only gate; no F0 or intervention outcomes can influence selection."""
import math

def content_pass(row):
    w=row.get('asr',{}).get('normalized_wer',{}).get('wer')
    return row.get('status')=='complete' and isinstance(w,(int,float)) and math.isfinite(w) and 0<=w<=.2 and row.get('stop_trace',{}).get('hit_token_limit') is False

def earliest_passing(attempts):
    for attempt,row in sorted(attempts,key=lambda x:x[0]):
        if content_pass(row):return attempt,row
    return None
