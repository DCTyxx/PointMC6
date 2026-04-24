import os
from glob import glob

import shutil


def backup_project(save_dir, folders_to_save=['backbone', 's3dis']):
    """
    save_dir: 实验结果保存的根目录 (例如: ./experiments/exp_1)
    folders_to_save: 需要备份的文件夹列表
    """
    # 1. 创建备份目标文件夹
    code_backup_path = os.path.join(save_dir, 'code_backup')
    os.makedirs(code_backup_path, exist_ok=True)

    # 2. 备份根目录下的所有 .py 文件 (通常是 train.py, config.py)
    root_files = glob('*.py')
    for f in root_files:
        shutil.copy(f, code_backup_path)

    # 3. 递归备份指定的子文件夹
    for folder in folders_to_save:
        if os.path.exists(folder):
            dest_folder = os.path.join(code_backup_path, folder)
            # 如果目标文件夹已存在则先删除，避免 shutil.copytree 报错
            if os.path.exists(dest_folder):
                shutil.rmtree(dest_folder)
            # 仅备份 .py 文件，忽略数据文件和缓存
            shutil.copytree(folder, dest_folder, 
                            ignore=shutil.ignore_patterns('*.pyc', '__pycache__', '*.pth', '*.data'))
    
    print(f"✅ 实验代码已成功备份至: {code_backup_path}")





