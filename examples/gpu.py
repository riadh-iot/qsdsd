import time

import torch
from PIL import Image

from hy3dgen.rembg import BackgroundRemover
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
images = {
    'assets/example_mv_images/15/IMG_7716_no_bg.png',
    'assets/example_mv_images/15/IMG_7717_no_bg.png',
    'assets/example_mv_images/15/IMG_7718_no_bg.png',
    'assets/example_mv_images/15/IMG_7719_no_bg.png',
    'assets/example_mv_images/15/IMG_7720_no_bg.png',
    'assets/example_mv_images/15/IMG_7721_no_bg.png',
    'assets/example_mv_images/15/IMG_7722_no_bg.png',
    'assets/example_mv_images/15/IMG_7723_no_bg.png',
    'assets/example_mv_images/15/IMG_7724_no_bg.png',
    'assets/example_mv_images/15/IMG_7725_no_bg.png',
    'assets/example_mv_images/15/IMG_7726_no_bg.png',
    'assets/example_mv_images/15/IMG_7727_no_bg.png',       
    'assets/example_mv_images/15/IMG_7728_no_bg.png',
    'assets/example_mv_images/15/IMG_7729_no_bg.png',
    'assets/example_mv_images/15/IMG_7730_no_bg.png',
    'assets/example_mv_images/15/IMG_7731_no_bg.png',
    'assets/example_mv_images/15/IMG_7732_no_bg.png',
    'assets/example_mv_images/15/IMG_7733_no_bg.png',
    'assets/example_mv_images/15/IMG_7734_no_bg.png',
    'assets/example_mv_images/15/IMG_7735_no_bg.png',
    'assets/example_mv_images/15/IMG_7736_no_bg.png',
    'assets/example_mv_images/15/IMG_7737_no_bg.png',
    'assets/example_mv_images/15/IMG_7738_no_bg.png',
    'assets/example_mv_images/15/IMG_7739_no_bg.png',
    'assets/example_mv_images/15/IMG_7740_no_bg.png'
}

rembg = BackgroundRemover()

loaded_images = []

for path in images:
    image = Image.open(path).convert("RGBA")
    if image.mode == "RGB":
        image = rembg(image)
    loaded_images.append(image)
    print(path)

print("test")

pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
    'tencent/Hunyuan3D-2mv',
    subfolder='hunyuan3d-dit-v2-mv-turbo',
    variant='fp16'
)

pipeline.enable_flashvdm()

start_time = time.time()
mesh = pipeline(
    image=images,
    num_inference_steps=50,
    octree_resolution=380,
    num_chunks=20000,
    generator=torch.manual_seed(12345),
    output_type='trimesh'
)[0]
print("--- %s seconds ---" % (time.time() - start_time))
mesh.export(f'demo_mv.glb')
