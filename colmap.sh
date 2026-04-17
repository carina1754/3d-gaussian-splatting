# 모든 씬 + 스테레오 (기본값)
# python convert_vkitti2_to_colmap.py --vkitti2_root ./data/vkitti2 --output_dir colmap

# 모든 씬 + 왼쪽 카메라만
# python convert_vkitti2_to_colmap.py --vkitti2_root ./data/vkitti2 --camera_id 0 --output_dir colmap

# Scene01만 + 스테레오
python convert_vkitti2_to_colmap.py --vkitti2_root ./data/vkitti2 --scene Scene01 --camera_id both --output_dir colmap
