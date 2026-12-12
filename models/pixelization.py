#!/usr/bin/python

import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from models.networks import define_G
from pathlib import Path
import glob
import os


class Model():
    def __init__(self, device="cuda"):
        self.device = torch.device(device)
        self.G_A_net = None
        self.alias_net = None
        self.style_code = None

    def load(self):
        def load_network(kind, filename):
            # Load unwrapped state on the CPU before moving to the requested
            # device. Training checkpoints may include DataParallel prefixes.
            net = define_G(3, 3, 64, kind, 'instance', False, 'normal', 0.02)
            from models.verify_models import verified_path
            state = torch.load(verified_path(filename), weights_only=True, map_location='cpu')
            torch.nn.modules.utils.consume_prefix_in_state_dict_if_present(state, 'module.')
            net.load_state_dict(state)
            return net.eval().to(self.device)

        with torch.no_grad():
            self.G_A_net = load_network('c2pGen', '160_net_G_A.pth')
            self.alias_net = load_network('antialias', 'alias_net.pth')
            with Image.open(Path(__file__).with_name('reference.png')) as reference:
                ref = process(greyscale(reference)).to(self.device)
            # The reference is identical across all frames of every clip.
            self.style_code = self.G_A_net.PBEnc(ref)

    def pixelize_image(self, image):
        with torch.no_grad():
            content = self.G_A_net.RGBEnc(process(image.convert('RGB')).to(self.device))
            result, _ = self.G_A_net.fuse(content, self.style_code)
            return to_image(self.alias_net(result))

    def pixelize(self, in_img, out_img):
        with Image.open(in_img) as image:
            result = self.pixelize_image(image)
        result.save(out_img)


def greyscale(img):
    gray = np.array(img.convert('L'))
    tmp = np.expand_dims(gray, axis=2)
    tmp = np.concatenate((tmp, tmp, tmp), axis=-1)
    return Image.fromarray(tmp)

def process(img):
    ow,oh = img.size

    nw = int(round(ow / 4) * 4)
    nh = int(round(oh / 4) * 4)

    left = (ow - nw)//2
    top = (oh - nh)//2
    right = left + nw
    bottom = top + nh

    img = img.crop((left, top, right, bottom))

    trans = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

    return trans(img)[None, :, :, :]

def to_image(tensor):
    img = tensor.detach()[0].cpu().float().numpy()
    img = (np.transpose(img, (1, 2, 0)) + 1) / 2.0 * 255.0
    img = img.astype(np.uint8)
    img = Image.fromarray(img)
    img = img.resize((img.size[0]//4, img.size[1]//4), resample=Image.Resampling.NEAREST)
    img = img.resize((img.size[0]*4, img.size[1]*4), resample=Image.Resampling.NEAREST)
    return img


def resized(image, target_size):
    ratio = image.width / image.height
    size = ((target_size, int(target_size / ratio)) if image.width < image.height
            else (int(target_size * ratio), target_size))
    return image.resize(size, Image.Resampling.NEAREST)


def pixelize_cli():
    import argparse
    import os
    parser = argparse.ArgumentParser(description='Pixelization')
    parser.add_argument('--input', type=str, default=None, required=True, help='path to image or directory')
    parser.add_argument('--output', type=str, default=None, required=False, help='path to save image/images')
    parser.add_argument('--cpu', action='store_true', help='use CPU instead of GPU')
    parser.add_argument('--target_size', type=int, default=0, help='Target size for the smallest side (0 to disable resizing)') # Added argument


    args = parser.parse_args()
    in_path = args.input
    out_path = args.output
    use_cpu = args.cpu
    target_size = args.target_size  # Get target_size from arguments

    if not os.path.exists("alias_net.pth"):
        print("missing models")

    pairs = []

    if os.path.isdir(in_path):
        in_images = glob.glob(in_path + "/*.png") + glob.glob(in_path + "/*.jpg")
        if not out_path:
            out_path = os.path.join(in_path, "outputs")
        if not os.path.exists(out_path):
            os.makedirs(out_path)
        elif os.path.isfile(out_path):
            print("output cant be a file if input is a directory")
            return
        for i in in_images:
            pairs += [(i, i.replace(in_path, out_path))]
    elif os.path.isfile(in_path):
        if not out_path:
            base, ext = os.path.splitext(in_path)
            out_path = base+"_pixelized"+ext
        else:
            if os.path.isdir(out_path):
                _, file = os.path.split(in_path)
                out_path = os.path.join(out_path, file)
        pairs = [(in_path, out_path)]
    
    m = Model(device = "cpu" if use_cpu else "cuda")
    m.load()

    for in_file, out_file in pairs:
        print("PROCESSING", in_file, "TO", out_file)

        with Image.open(in_file) as image:
            prepared = resized(image, target_size * 4) if target_size > 0 else image
            result = m.pixelize_image(prepared)
        if target_size > 0:
            result = resized(result, target_size)
        result.save(out_file)


if __name__ == "__main__":
    pixelize_cli()
