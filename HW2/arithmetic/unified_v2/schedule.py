import math
def schedule(step,total,cfg):
    warm=max(1,round(total*cfg['warmup_fraction']))
    if step<warm:return cfg['learning_rate']*(step+1)/warm
    progress=(step-warm)/max(1,total-warm-1)
    return cfg['learning_rate']*(cfg['lr_floor_ratio']+(1-cfg['lr_floor_ratio'])*(1+math.cos(math.pi*progress))/2)
