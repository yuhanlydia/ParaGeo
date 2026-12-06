"""New diagnostic content gate; never alters historical B2 acceptance."""
import math

def content_gate(rows, planned_ids):
    expected=set(planned_ids)
    if len(expected)!=len(planned_ids):raise ValueError('Duplicate planned IDs')
    ids=[r['pair_id'] for r in rows]
    if len(set(ids))!=len(ids):raise ValueError('Duplicate result IDs')
    if set(ids)-expected:raise ValueError('Unplanned result IDs')
    complete=len(rows)==len(expected) and all(r.get('status')=='complete' for r in rows)
    values=[];errors=words=0;review_pending=[];failures=[]
    for r in rows:
        w=r.get('asr',{}).get('normalized_wer',{})
        v=w.get('wer');n=w.get('reference_words');e=w.get('errors')
        if v is None or not math.isfinite(v) or not n or e is None:
            complete=False;continue
        values.append(v);errors+=e;words+=n
        # Explicit review is required; missing review must not silently pass.
        review=r.get('content_failure_review')
        if review is None:review_pending.append(r['pair_id'])
        elif review.get('unrelated_monologue') or review.get('whole_segment_omission') or review.get('obvious_truncation') or review.get('obvious_repetition'):failures.append(r['pair_id'])
    mean=sum(values)/len(values) if values else None
    corpus=errors/words if words else None
    maximum=max(values) if values else None
    numeric=complete and len(values)==len(expected) and bool(values) and mean<=.05 and corpus<=.05 and maximum<=.2
    return {'planned':len(expected),'observed':len(rows),'complete':complete,'mean_utterance_wer':mean,'corpus_wer':corpus,'max_wer':maximum,'numeric_pass':numeric,'review_pending':review_pending,'content_failure_ids':failures,'passed':numeric and not review_pending and not failures,'thresholds':{'mean_wer':.05,'corpus_wer':.05,'max_wer':.2,'semantic_failures':0},'scope':'Development engineering gate; WAV ASR, not model-emitted text; no test row exclusion'}
