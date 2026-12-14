"""Select minimum validation CE; patience ignores accuracy and format fluctuations."""
def update_selection(state, result, cfg, epoch):
    score=[-result['loss'],result['correct'],result['format_rate']]
    improved=score>state['best_score']
    progress=result['loss'] < state.get('patience_best_loss',float('inf'))-cfg['early_stop_min_delta']
    if progress: state['patience_best_loss']=result['loss']
    state['stale']=0 if progress else state['stale']+1
    state['best_format']=max(state.get('best_format',0.0),result['format_rate'])
    state['best_loss']=min(state['best_loss'],result['loss']);state['best_correct']=max(state['best_correct'],result['correct'])
    if improved: state['best_score']=score
    state.update(stopped=state['stale']>=cfg['early_stop_patience'])
    return improved
