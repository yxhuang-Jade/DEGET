from utils import parse_common_args, set_seed
from data_utils import prepare_data
if __name__ == '__main__':
    _, cfg=parse_common_args('Preprocess Amazon Reviews 2014 and print statistics')
    set_seed(cfg.get('rand_seed',2024), bool(cfg.get('reproducibility',True)))
    cfg=prepare_data(cfg)
    print('[Amazon2014] ready data_dir=%s dataset=%s'%(cfg['data_dir'],cfg['dataset']))
