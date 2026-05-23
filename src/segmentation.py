import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image


class SegmentationModel:
    def __init__(self, model_name: str = "deeplabv3_resnet50",
                 device: str = "cuda", confidence_threshold: float = 0.5,
                 num_classes: int = 21):
        self.device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
        self.confidence_threshold = confidence_threshold

        if model_name.startswith("smp_"):
            self.model, self.transform = self._load_smp(model_name[4:], num_classes)
        else:
            self.model, self.transform = self._load_tv(model_name)

        self.model.to(self.device).eval()
        self._can_disable_grad()

    def _can_disable_grad(self):
        for p in self.model.parameters():
            p.requires_grad_(False)

    @staticmethod
    def _load_tv(name: str):
        import torchvision.models.segmentation as seg_models
        weights_map = {
            "deeplabv3_resnet50": ("DeepLabV3_ResNet50_Weights", seg_models.deeplabv3_resnet50),
            "deeplabv3_resnet101": ("DeepLabV3_ResNet101_Weights", seg_models.deeplabv3_resnet101),
            "fcn_resnet50": ("FCN_ResNet50_Weights", seg_models.fcn_resnet50),
            "fcn_resnet101": ("FCN_ResNet101_Weights", seg_models.fcn_resnet101),
            "lraspp_mobilenetv3": ("LRASPP_MobileNet_V3_Large_Weights", seg_models.lraspp_mobilenet_v3_large),
        }
        if name not in weights_map:
            raise ValueError(f"Unsupported TV model: {name}. Choose from {list(weights_map.keys())}")

        weights_cls_name, model_fn = weights_map[name]
        weights_cls = getattr(seg_models, weights_cls_name)
        weights = weights_cls.DEFAULT
        model = model_fn(weights=weights)
        return model, weights.transforms()

    @staticmethod
    def _load_smp(name: str, num_classes: int):
        import segmentation_models_pytorch as smp

        arch_enc_map = {
            "unet_resnet50": ("Unet", "resnet50"),
            "unet_resnet101": ("Unet", "resnet101"),
            "unetplusplus_resnet50": ("UnetPlusPlus", "resnet50"),
            "deeplabv3plus_resnet50": ("DeepLabV3Plus", "resnet50"),
            "deeplabv3plus_resnet101": ("DeepLabV3Plus", "resnet101"),
            "manet_resnet50": ("MAnet", "resnet50"),
            "linknet_resnet50": ("Linknet", "resnet50"),
            "fpn_resnet50": ("FPN", "resnet50"),
            "pspnet_resnet50": ("PSPNet", "resnet50"),
        }
        if name not in arch_enc_map:
            raise ValueError(f"Unsupported SMP model: {name}. Choose from {list(arch_enc_map.keys())}")

        arch_name, enc_name = arch_enc_map[name]
        arch_cls = getattr(smp, arch_name)
        model = arch_cls(encoder_name=enc_name, encoder_weights="imagenet",
                         in_channels=3, classes=num_classes)

        from torchvision.transforms import Compose, Resize, ToTensor, Normalize
        self_size = 512
        transform = Compose([
            Resize((self_size, self_size), interpolation=Image.BILINEAR),
            ToTensor(),
            Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        return model, transform

    @torch.no_grad()
    def predict(self, image: np.ndarray) -> np.ndarray:
        pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        inp = self.transform(pil_img).unsqueeze(0).to(self.device)
        out = self.model(inp)
        if isinstance(out, dict) and "out" in out:
            out = out["out"]
        prob = F.softmax(out, dim=1)
        return prob.cpu().numpy()

    def get_person_mask(self, image: np.ndarray,
                        person_class: int = 15) -> np.ndarray:
        prob_map = self.predict(image)
        person_prob = prob_map[0, person_class]
        mask = (person_prob > self.confidence_threshold).astype(np.uint8) * 255
        h, w = image.shape[:2]
        if mask.shape != (h, w):
            mask = (cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8) * 255
        return mask

    def get_person_prob_map(self, image: np.ndarray,
                            person_class: int = 15) -> np.ndarray:
        prob_map = self.predict(image)
        person_prob = prob_map[0, person_class]
        h, w = image.shape[:2]
        if person_prob.shape != (h, w):
            person_prob = cv2.resize(person_prob, (w, h), interpolation=cv2.INTER_LINEAR)
        return person_prob
