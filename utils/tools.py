import logging
import os
import shutil
from glob import glob


def backup_project(save_dir, folders_to_save=None):
    """
    Back up source code used by an experiment.

    Args:
        save_dir: experiment directory, e.g. exp/s3dis-000-l-run.
        folders_to_save: source folders to copy into save_dir/code_backup.
    """
    if folders_to_save is None:
        folders_to_save = ['backbone', 's3dis']

    code_backup_path = os.path.join(save_dir, 'code_backup')
    os.makedirs(code_backup_path, exist_ok=True)

    for file_path in glob('*.py'):
        shutil.copy2(file_path, code_backup_path)

    ignore = shutil.ignore_patterns(
        '*.pyc', '__pycache__', '*.pth', '*.pt', '*.ckpt', '*.data'
    )
    for folder in folders_to_save:
        if not os.path.exists(folder):
            logging.warning(f'Skip missing source folder during backup: {folder}')
            continue
        dest_folder = os.path.join(code_backup_path, folder)
        if os.path.exists(dest_folder):
            shutil.rmtree(dest_folder)
        shutil.copytree(folder, dest_folder, ignore=ignore)

    logging.info(f'Backed up experiment code to: {code_backup_path}')
    print(f'实验代码已成功备份至: {code_backup_path}')
    return code_backup_path


def backup_checkpoint(cfg, dst_name=None):
    """Back up cfg.ckpt into cfg.exp_dir and record its original path."""
    ckpt = getattr(cfg, 'ckpt', '')
    exp_dir = getattr(cfg, 'exp_dir', '')
    if ckpt is None or str(ckpt).strip() == '':
        logging.warning('Checkpoint path is empty; skip checkpoint backup.')
        return None
    if exp_dir is None or str(exp_dir).strip() == '':
        logging.warning('Experiment directory is empty; skip checkpoint backup.')
        return None

    ckpt = os.path.abspath(os.path.expanduser(str(ckpt)))
    exp_dir = os.path.abspath(os.path.expanduser(str(exp_dir)))
    if not os.path.isfile(ckpt):
        logging.warning(f'Checkpoint file does not exist, skip backup: {ckpt}')
        return None

    os.makedirs(exp_dir, exist_ok=True)
    if dst_name is None:
        dst_name = os.path.basename(ckpt) or 'loaded.ckpt'
    dst = os.path.join(exp_dir, dst_name)

    try:
        if os.path.exists(dst) and os.path.samefile(ckpt, dst):
            logging.info(f'Checkpoint already in experiment directory: {dst}')
        else:
            shutil.copy2(ckpt, dst)
            logging.info(f'Backed up checkpoint: {ckpt} -> {dst}')
    except OSError as exc:
        logging.warning(f'Failed to backup checkpoint {ckpt} -> {dst}: {exc}')
        return None

    meta_path = os.path.join(exp_dir, 'loaded_ckpt.txt')
    with open(meta_path, 'w') as f:
        f.write(f'source={ckpt}\n')
        f.write(f'backup={dst}\n')
    cfg.loaded_ckpt_backup = dst
    return dst
