"""All-planned-case content/style accounting for prospective diagnostics."""
import math

def joint_success(planned_ids, measurements, *, min_effect, max_wer=.2):
    """Threshold must be specified in the frozen caller protocol, not fitted here.

    effect is an already-oriented acoustic delta. None remains missing. Content
    review booleans mean actual WAV has/has not passed explicit semantic review.
    Unreviewed rows are unresolved and never silently accepted.
    """
    if not math.isfinite(min_effect) or min_effect<=0:
        raise ValueError('A positive prespecified effect threshold is required')
    if not math.isfinite(max_wer) or max_wer<0:raise ValueError('Invalid WER limit')
    planned=list(planned_ids)
    if len(set(planned))!=len(planned):raise ValueError('Duplicate planned identity')
    indexed={}
    for row in measurements:
        key=row['pair_id']
        if key in indexed or key not in planned:raise ValueError('Duplicate or unplanned result')
        indexed[key]=row
    result=[]
    for key in planned:
        row=indexed.get(key);reasons=[]
        if row is None:
            result.append({'pair_id':key,'success':False,'effect':None,'reasons':['missing_result']});continue
        for side in ['candidate','baseline']:
            wer=row.get(side+'_wer')
            if wer is None or not math.isfinite(wer):reasons.append(side+'_wer_missing')
            elif wer>max_wer or wer<0:reasons.append(side+'_content_error')
            review=row.get(side+'_content_review')
            if review is None:reasons.append(side+'_review_pending')
            elif review is not True:reasons.append(side+'_review_failed')
        effect=row.get('effect')
        if effect is None or not math.isfinite(effect):
            effect=None;reasons.append('effect_missing')
        elif effect<min_effect:reasons.append('effect_below_threshold')
        result.append({'pair_id':key,'success':not reasons,'effect':effect,'reasons':reasons})
    success=sum(r['success'] for r in result)
    return {'planned':len(planned),'observed':len(indexed),'successes':success,
            'joint_success_rate':success/len(planned) if planned else None,
            'min_effect':min_effect,'max_wer':max_wer,'rows':result,
            'scope':'All planned identities; content/baseline failures are unsuccessful, acoustic values are not imputed'}
