"""Unchanged spherical Gaussian/coordinate methods from longlong.yu. See ports_manifest.json."""
import math,torch
from torch import Tensor
import torch.nn.functional as F
from typing import Union,Tuple,List
FLOAT_EPS=torch.finfo(torch.float).eps
class SphereImageUtils:
    @classmethod
    def sbox_area(cls, sbox: Tensor, radius: float = 1) -> Tensor:
        """ Compute the area of the sbox. """
        return cls.fov_area(
            alpha=sbox[..., 2], 
            beta=sbox[..., 3], 
            radius=radius
        )
    @staticmethod
    def theta_phi2pxpy(
        theta_phi: Union[Tensor, Tuple[Tensor, Tensor]], 
        w: Union[int, Tensor], 
        h: Union[int, Tensor],
        clamp: bool = True,
    ) -> Tensor:
        """ 
        Args:
            clamp: whether to ensure the return data to be int
        """
        px = (theta_phi[0] / torch.pi + 1) * 0.5 * (w - 1)
        py = (0.5 - theta_phi[1] / torch.pi) * (h - 1)
        if clamp:
            px = torch.clamp(px.round(), 0, w - 1)
            py = torch.clamp(py.round(), 0, h - 1)
            return torch.stack((px, py)).int()
        else:
            return torch.stack((px, py)) 
    @staticmethod
    def pxpy2theta_phi(
        pxpy: Union[Tensor, Tuple[Tensor, Tensor]],
        w: Union[int, Tensor], 
        h: Union[int, Tensor]
    ) -> Tensor:
        theta = (pxpy[0] / (w - 1) - 0.5) * 2 * torch.pi
        phi = (0.5 - pxpy[1] / (h - 1)) * torch.pi
        return torch.stack((theta, phi))
    @staticmethod
    def theta_phi2xyz(theta_phi: Union[Tensor, Tuple[Tensor, Tensor]]) -> Tensor:
        x_3d = torch.cos(theta_phi[1]) * torch.sin(theta_phi[0])
        y_3d = torch.sin(theta_phi[1])
        z_3d = torch.cos(theta_phi[1]) * torch.cos(theta_phi[0])
        return torch.stack((x_3d, y_3d, z_3d))
    @staticmethod
    def rotate(
        n: Tensor, 
        xyz: Tensor, 
        gamma: Union[Tensor, float] = 0
    ) -> Tensor:
        """ 
        n must be a unit vector.
        For gamma, counterclockwise is positive. 
        """
        n11 = (n[0] ** 2) * (1 - torch.cos(gamma)) + torch.cos(gamma)
        n12 = n[0] * n[1] * (1 - torch.cos(gamma)) - n[2] * torch.sin(gamma)
        n13 = n[0] * n[2] * (1 - torch.cos(gamma)) + n[1] * torch.sin(gamma)

        n21 = n[0] * n[1] * (1 - torch.cos(gamma)) + n[2] * torch.sin(gamma)
        n22 = (n[1] ** 2) * (1 - torch.cos(gamma)) + torch.cos(gamma)
        n23 = n[1] * n[2] * (1 - torch.cos(gamma)) - n[0] * torch.sin(gamma)

        n31 = n[0] * n[2] * (1 - torch.cos(gamma)) - n[1] * torch.sin(gamma)
        n32 = n[1] * n[2] * (1 - torch.cos(gamma)) + n[0] * torch.sin(gamma)
        n33 = (n[2] ** 2) * (1 - torch.cos(gamma)) + torch.cos(gamma)

        x, y, z = xyz[0], xyz[1], xyz[2]
        xx = n11 * x + n12 * y + n13 * z
        yy = n21 * x + n22 * y + n23 * z
        zz = n31 * x + n32 * y + n33 * z

        return torch.stack((xx, yy, zz))
    @classmethod
    def gen_gaussian_target(
        cls,
        center_heatmap: Tensor, 
        sboxes: Tensor,
        threshold: float = 0.3,
        auto_ajust: bool = False,
    ) -> Tensor:
        """ Generate center-point Gaussian distributions based on sboxes; algorithm referenced from PANDORA. """
        h, w = center_heatmap.shape[-2:]
        normals = cls.sboxes_normals(sboxes)
        
        xs = torch.linspace(
            -torch.pi, 
            torch.pi, 
            steps=w, 
            device=center_heatmap.device, 
            dtype=center_heatmap.dtype
        )
        ys = torch.linspace(
            torch.pi / 2, 
            -torch.pi / 2, 
            steps=h, 
            device=center_heatmap.device, 
            dtype=center_heatmap.dtype
        )
        ys, xs = torch.meshgrid([ys, xs], indexing='ij')
        theta_phis = torch.stack((xs, ys), dim=-1).permute(2, 0, 1)
        xyzs = cls.theta_phi2xyz(theta_phis.view(2, -1)).view(3, h, w).permute(1, 2, 0)
        sboxes = sboxes.permute(1, 0)
        cts = cls.theta_phi2xyz(sboxes[0:2]).permute(1, 0)
        
        # Dynamically adjust the radius.
        if auto_ajust:
            areas = SphereImageUtils.sbox_area(sboxes.permute(1, 0))
            ratios = -torch.log10(areas).int()
            ratios = torch.clamp(ratios, min=0, max=5)
            threshold = cts.new_tensor([threshold] * sboxes.shape[-1]) / (ratios * 2 + 1)
        
        sigma_ws = torch.tan(sboxes[2] / 2)
        sigma_ws = cls.gaussian2D_radius(det_size=(sigma_ws, sigma_ws), min_overlap=threshold)
        sigma_hs = torch.tan(sboxes[3] / 2)
        sigma_hs = cls.gaussian2D_radius(det_size=(sigma_hs, sigma_hs), min_overlap=threshold)
        
        for ct, normal, sigma_w, sigma_h in zip(
            cts, normals, sigma_ws, sigma_hs
        ):
            u_mask = xyzs @ normal[0] >= 0
            r_mask = xyzs @ normal[1] >= 0
            d_mask = xyzs @ normal[2] >= 0
            l_mask = xyzs @ normal[3] >= 0
            mask = u_mask & r_mask & d_mask & l_mask
            
            target_heatmap = torch.zeros_like(center_heatmap)
            
            masked_xyzs = xyzs[mask] / (xyzs[mask] @ ct)[..., None].expand(-1, 3)
            masked_xyzs -= ct
            
            masked_w = masked_xyzs @ normal[4] 
            maksed_h = masked_xyzs @ normal[5]
             
            target_heatmap[mask] = (-0.5 * ((masked_w / sigma_w) ** 2 + (maksed_h / sigma_h) ** 2)).exp() 
            
            # The point with the maximum probability must be set to 1; otherwise, the positive loss in Gaussian focal loss will always be zero.
            tmp = target_heatmap.flatten()
            tmp[torch.argmax(tmp)] = 1.
            target_heatmap = tmp.view_as(target_heatmap)
            
            target_heatmap[target_heatmap < torch.finfo(target_heatmap.dtype).eps * target_heatmap.max()] = 0
        
            torch.max(center_heatmap, target_heatmap, out=center_heatmap)
        return center_heatmap
    @classmethod
    def sboxes_normals(cls, sboxes: Tensor) -> Tensor:
        """ 
        Compute the normal vectors from the sbox and return them in the order: Up, Right, Down, Left. 
        Counterclockwise is positive, and normals point inward to the sbox. 
        """
        sboxes = sboxes.permute(1, 0)
        cts = cls.theta_phi2xyz(sboxes[0:2]).permute(1, 0)
        up_vector = cts.new_tensor([0., 1, 0])
        
        h_normals = torch.cross(up_vector[None], cts, dim=-1)
        h_normals = F.normalize(h_normals, p=2, dim=-1)
        h_normals = cls.rotate(
            n=cts.permute(1, 0),
            xyz=h_normals.permute(1, 0),
            gamma=sboxes[4],
        )
      
        v_normals = torch.cross(cts, h_normals.permute(1, 0), dim=-1)
        v_normals = F.normalize(v_normals, p=2, dim=-1).permute(1, 0)
        
        down_normals = cls.rotate(
            n=h_normals,
            xyz=v_normals,
            gamma=sboxes[3] / 2
        )
        up_normals = cls.rotate(
            n=h_normals,
            xyz=-v_normals,
            gamma=-sboxes[3] / 2
        )
        l_normals = cls.rotate(
            n=v_normals,
            xyz=h_normals,
            gamma=-sboxes[2] / 2,
        )
        r_normals = cls.rotate(
            n=v_normals,
            xyz=-h_normals,
            gamma=sboxes[2] / 2,
        )
        normals = torch.stack((
            up_normals, r_normals, 
            down_normals, l_normals, 
            h_normals, v_normals
        ), dim=1)
        return F.normalize(normals.permute(2, 1, 0), p=2, dim=-1)
    @staticmethod
    def gaussian2D_radius(
        det_size: Union[Tensor, Tuple[Tensor, Tensor]], 
        min_overlap: Union[float, Tensor] = 0.3
    ) -> Tensor:
        """
        Generate 2D gaussian radius.
        Modified from mmdet.utils.gaussian_radius to support Tensor.
        
        Args:
            det_size: (H, W)，shape is (N, 2).
        """
        height, width = det_size

        a1 = 1
        b1 = (height + width)
        c1 = width * height * (1 - min_overlap) / (1 + min_overlap)
        sq1 = torch.sqrt(b1**2 - 4 * a1 * c1)
        r1 = (b1 - sq1) / (2 * a1)

        a2 = 4
        b2 = 2 * (height + width)
        c2 = (1 - min_overlap) * width * height
        sq2 = torch.sqrt(b2**2 - 4 * a2 * c2)
        r2 = (b2 - sq2) / (2 * a2)

        a3 = 4 * min_overlap
        b3 = -2 * min_overlap * (height + width)
        c3 = (min_overlap - 1) * width * height
        sq3 = torch.sqrt(b3**2 - 4 * a3 * c3)
        r3 = (b3 + sq3) / (2 * a3)
        return torch.min(torch.stack((r1, r2, r3), dim=-1), dim=-1)[0]
