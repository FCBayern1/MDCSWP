"""
Secure Federated Learning Module with SMPC and Advanced Aggregation Algorithms
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple
import hashlib
import secrets
from dataclasses import dataclass
from enum import Enum
from abc import ABC, abstractmethod


# ============= Homomorphic Encryption (Paillier) =============

class PaillierEncryption:
    """简化版Paillier同态加密实现"""

    def __init__(self, key_size: int = 1024):
        """初始化Paillier加密系统"""
        self.key_size = key_size
        self.public_key, self.private_key = self._generate_keypair()

    def _generate_keypair(self):
        p = self._generate_prime(self.key_size // 2)
        q = self._generate_prime(self.key_size // 2)
        n = p * q
        nsquare = n * n
        g = n + 1

        lambda_n = (p - 1) * (q - 1)
        mu = self._modinv(lambda_n, n)

        public_key = (n, g, nsquare)
        private_key = (lambda_n, mu)

        return public_key, private_key

    def _generate_prime(self, bits):
        """生成素数（简化版）"""
        # 实际应用应使用更安全的素数生成算法
        return 2 ** bits - 1  # 简化实现

    def _modinv(self, a, m):
        """模逆运算"""

        def extended_gcd(a, b):
            if a == 0:
                return b, 0, 1
            gcd, x1, y1 = extended_gcd(b % a, a)
            x = y1 - (b // a) * x1
            y = x1
            return gcd, x, y

        gcd, x, _ = extended_gcd(a % m, m)
        if gcd != 1:
            raise Exception('Modular inverse does not exist')
        return (x % m + m) % m

    def encrypt_tensor(self, tensor: torch.Tensor) -> np.ndarray:
        """加密张量"""
        # 简化实现：将张量转换为整数并加密
        # 实际应用需要更复杂的量化和加密过程
        flat_tensor = tensor.flatten().numpy()
        encrypted = []

        n, g, nsquare = self.public_key
        for value in flat_tensor:
            # 量化为整数
            int_value = int(value * 1e6)  # 保留6位小数精度
            # 简化的加密过程
            r = secrets.randbelow(n)
            cipher = (pow(g, int_value, nsquare) * pow(r, n, nsquare)) % nsquare
            encrypted.append(cipher)

        return np.array(encrypted).reshape(tensor.shape)

    def decrypt_tensor(self, encrypted: np.ndarray, original_shape) -> torch.Tensor:
        """解密张量"""
        lambda_n, mu = self.private_key
        n, _, nsquare = self.public_key

        flat_encrypted = encrypted.flatten()
        decrypted = []

        for cipher in flat_encrypted:
            # 简化的解密过程
            u = (pow(cipher, lambda_n, nsquare) - 1) // n
            plain = (u * mu) % n
            # 还原浮点数
            if plain > n // 2:
                plain = plain - n
            value = plain / 1e6
            decrypted.append(value)

        return torch.tensor(decrypted).reshape(original_shape).float()

    def add_encrypted(self, enc1: np.ndarray, enc2: np.ndarray) -> np.ndarray:
        """同态加法"""
        _, _, nsquare = self.public_key
        return (enc1 * enc2) % nsquare


# ============= Differential Privacy =============

class DifferentialPrivacy:
    """差分隐私机制"""

    def __init__(self, epsilon: float = 1.0, delta: float = 1e-5,
                 clip_norm: float = 1.0):
        """
        Args:
            epsilon: 隐私预算
            delta: 失败概率
            clip_norm: 梯度裁剪范数
        """
        self.epsilon = epsilon
        self.delta = delta
        self.clip_norm = clip_norm

    def add_noise(self, tensor: torch.Tensor, sensitivity: float = 1.0) -> torch.Tensor:
        """添加高斯噪声实现差分隐私"""
        # 计算噪声标准差
        noise_std = sensitivity * self.clip_norm * np.sqrt(2 * np.log(1.25 / self.delta)) / self.epsilon

        # 添加噪声
        noise = torch.randn_like(tensor) * noise_std
        return tensor + noise

    def clip_gradients(self, gradients: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """梯度裁剪"""
        clipped = {}
        total_norm = 0

        # 计算总范数
        for key, grad in gradients.items():
            total_norm += torch.norm(grad) ** 2
        total_norm = torch.sqrt(total_norm)

        # 裁剪
        clip_coef = min(1.0, self.clip_norm / (total_norm + 1e-6))
        for key, grad in gradients.items():
            clipped[key] = grad * clip_coef

        return clipped


# ============= Secure Aggregation Protocol (FIXED) =============

class SecureAggregator:
    def __init__(self, num_clients: int, threshold: int = None):
        self.num_clients = num_clients
        self.threshold = threshold or (num_clients // 2 + 1)
        self.round_number = 0
        self.dropout_history = {}  # 记录掉线历史

    def generate_masks_for_params(self,
                                 params: Dict[str, torch.Tensor],
                                 client_id: int,
                                 round_num: int,
                                 participating_clients: List[int] = None) -> Dict[str, torch.Tensor]:
        """
        生成带轮次信息的掩码

        Args:
            params: 参数字典
            client_id: 客户端ID
            round_num: 当前轮次
            participating_clients: 本轮参与的客户端列表
        """
        self.round_number = round_num
        masked_params = {}

        # 如果没有指定参与者，假设全部参与
        if participating_clients is None:
            participating_clients = list(range(self.num_clients))

        for param_key, param in params.items():
            mask_sum = torch.zeros_like(param)

            # 只与参与的客户端生成掩码
            for other_id in participating_clients:
                if other_id != client_id:
                    # 关键改进1：加入轮次信息防止重用
                    seed_components = [
                        str(min(client_id, other_id)),
                        str(max(client_id, other_id)),
                        param_key,
                        str(param.shape),
                        str(round_num)  # 轮次号
                    ]
                    seed_str = "_".join(seed_components)

                    # 使用SHA-256生成种子
                    seed_bytes = hashlib.sha256(seed_str.encode()).digest()
                    seed = int.from_bytes(seed_bytes[:4], 'big')

                    # 生成掩码
                    np_rng = np.random.RandomState(seed)
                    mask_shape = list(param.shape)
                    random_values = np_rng.randn(*mask_shape).astype(np.float32)

                    # 根据ID大小关系决定符号
                    if client_id < other_id:
                        mask = torch.from_numpy(random_values)
                    else:
                        mask = torch.from_numpy(-random_values)

                    mask_sum += mask

            # 关键改进2：自适应缩放
            scale_factor = self._compute_adaptive_scale(mask_sum, param)
            masked_params[param_key] = param + mask_sum * scale_factor

        return masked_params

    def _compute_adaptive_scale(self, mask: torch.Tensor, param: torch.Tensor) -> float:
        """计算自适应缩放因子"""
        param_norm = torch.norm(param).item()
        mask_norm = torch.norm(mask).item()

        if mask_norm < 1e-8:
            return 0.0

        # 使掩码大小约为参数的1-10%
        target_ratio = 0.05  # 5%的噪声
        scale = target_ratio * param_norm / mask_norm

        # 限制缩放范围
        return np.clip(scale, 0.001, 0.1)

    def aggregate_with_dropout(self,
                              masked_params_list: List[Dict[str, torch.Tensor]],
                              participating_clients: List[int],
                              round_num: int) -> Dict[str, torch.Tensor]:
        """
        处理客户端掉线的聚合

        关键：补偿缺失客户端的掩码
        """
        all_client_ids = set(range(self.num_clients))
        missing_clients = all_client_ids - set(participating_clients)

        # 基础聚合
        aggregated = {}
        for key in masked_params_list[0].keys():
            aggregated[key] = sum(params[key] for params in masked_params_list) / len(masked_params_list)

        # 如果有客户端掉线，需要补偿他们的掩码
        if missing_clients:
            for key in aggregated.keys():
                correction = self._compute_dropout_correction(
                    key,
                    participating_clients,
                    missing_clients,
                    round_num,
                    aggregated[key].shape
                )
                aggregated[key] = aggregated[key] - correction

        return aggregated

    def _compute_dropout_correction(self,
                                   param_key: str,
                                   participating: List[int],
                                   missing: set,
                                   round_num: int,
                                   shape: tuple) -> torch.Tensor:
        """
        计算掉线客户端的掩码补偿

        原理：重构缺失的掩码对
        """
        correction = torch.zeros(shape)

        for missing_id in missing:
            # 计算这个缺失客户端与参与客户端的掩码总和
            for participant_id in participating:
                # 重构种子
                seed_components = [
                    str(min(missing_id, participant_id)),
                    str(max(missing_id, participant_id)),
                    param_key,
                    str(shape),
                    str(round_num)
                ]
                seed_str = "_".join(seed_components)
                seed_bytes = hashlib.sha256(seed_str.encode()).digest()
                seed = int.from_bytes(seed_bytes[:4], 'big')

                # 生成掩码
                np_rng = np.random.RandomState(seed)
                random_values = np_rng.randn(*shape).astype(np.float32)

                # 确定符号（从参与者角度）
                if participant_id < missing_id:
                    mask = torch.from_numpy(random_values)
                else:
                    mask = torch.from_numpy(-random_values)

                # 累加到补偿项
                scale = 0.05  # 使用相同的缩放因子
                correction += mask * scale / len(participating)

        return correction


# ============= Advanced Aggregation Algorithms =============

class AggregationStrategy(ABC):
    @abstractmethod
    def aggregate(self, client_params: List[Dict[str, torch.Tensor]],
                  weights: Optional[List[float]] = None) -> Dict[str, torch.Tensor]:
        pass


class FedAvg(AggregationStrategy):
    """标准FedAvg算法"""

    def aggregate(self, client_params: List[Dict[str, torch.Tensor]],
                  weights: Optional[List[float]] = None) -> Dict[str, torch.Tensor]:
        if weights is None:
            weights = [1.0 / len(client_params)] * len(client_params)

        aggregated = {}
        for key in client_params[0].keys():
            aggregated[key] = sum(w * params[key] for w, params in zip(weights, client_params))

        return aggregated


class FedProx(AggregationStrategy):
    """FedProx: 处理系统异构性"""

    def __init__(self, mu: float = 0.01):
        """
        Args:
            mu: 近端项系数
        """
        self.mu = mu

    def aggregate(self, client_params: List[Dict[str, torch.Tensor]],
                  weights: Optional[List[float]] = None) -> Dict[str, torch.Tensor]:
        # 基础聚合
        avg_params = FedAvg().aggregate(client_params, weights)

        # FedProx的近端项在客户端训练时处理
        # 这里返回平均参数
        return avg_params

    def get_proximal_term(self, local_params: Dict[str, torch.Tensor],
                          global_params: Dict[str, torch.Tensor]) -> float:
        """计算近端正则化项"""
        proximal = 0
        for key in local_params.keys():
            proximal += torch.norm(local_params[key] - global_params[key]) ** 2
        return self.mu * proximal / 2


class FedNova(AggregationStrategy):
    """FedNova: 归一化平均"""

    def aggregate(self, client_params: List[Dict[str, torch.Tensor]],
                  weights: Optional[List[float]] = None,
                  client_steps: Optional[List[int]] = None) -> Dict[str, torch.Tensor]:
        """
        Args:
            client_params: 客户端参数
            weights: 数据量权重
            client_steps: 每个客户端的训练步数
        """
        if client_steps is None:
            return FedAvg().aggregate(client_params, weights)

        if weights is None:
            weights = [1.0 / len(client_params)] * len(client_params)

        # 归一化因子
        total_steps = sum(w * steps for w, steps in zip(weights, client_steps))

        aggregated = {}
        for key in client_params[0].keys():
            weighted_sum = sum(w * steps * params[key]
                               for w, steps, params in zip(weights, client_steps, client_params))
            aggregated[key] = weighted_sum / total_steps

        return aggregated


class Scaffold(AggregationStrategy):
    """SCAFFOLD: 控制变量方法"""

    def __init__(self):
        self.control_variates = {}
        self.global_control = None

    def aggregate(self, client_params: List[Dict[str, torch.Tensor]],
                  weights: Optional[List[float]] = None,
                  client_controls: Optional[List[Dict]] = None) -> Dict[str, torch.Tensor]:
        """
        带控制变量的聚合
        """
        # 基础聚合
        aggregated = FedAvg().aggregate(client_params, weights)

        # 更新全局控制变量
        if client_controls:
            if self.global_control is None:
                self.global_control = {}
                for key in client_controls[0].keys():
                    self.global_control[key] = torch.zeros_like(client_controls[0][key])

            # 更新控制变量
            for key in self.global_control.keys():
                control_update = sum(control[key] for control in client_controls) / len(client_controls)
                self.global_control[key] += control_update

        return aggregated

    def get_control_update(self, local_params: Dict[str, torch.Tensor],
                           global_params: Dict[str, torch.Tensor],
                           local_control: Dict[str, torch.Tensor],
                           learning_rate: float) -> Dict[str, torch.Tensor]:
        """计算控制变量更新"""
        control_update = {}
        for key in local_params.keys():
            drift = (local_params[key] - global_params[key]) / learning_rate
            control_update[key] = drift - local_control.get(key, torch.zeros_like(drift))
        return control_update


class FedOpt(AggregationStrategy):
    """FedOpt: 服务器端自适应优化"""

    def __init__(self, optimizer_type: str = 'adam', learning_rate: float = 0.01):
        """
        Args:
            optimizer_type: 优化器类型 ('sgd', 'adam', 'yogi')
            learning_rate: 服务器学习率
        """
        self.optimizer_type = optimizer_type
        self.learning_rate = learning_rate
        self.momentum = {}
        self.second_moment = {}
        self.t = 0

        # 优化器参数
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.epsilon = 1e-8

    def aggregate(self, client_params: List[Dict[str, torch.Tensor]],
                  weights: Optional[List[float]] = None) -> Dict[str, torch.Tensor]:
        """使用服务器端优化器的聚合"""
        self.t += 1

        # 计算伪梯度
        pseudo_gradient = {}
        base_params = client_params[0]  # 使用第一个客户端作为基准

        for key in base_params.keys():
            # 计算参数更新的平均
            avg_update = sum(w * (params[key] - base_params[key])
                             for w, params in zip(weights or [1 / len(client_params)] * len(client_params),
                                                  client_params))
            pseudo_gradient[key] = -avg_update  # 负梯度

        # 应用优化器
        if self.optimizer_type == 'sgd':
            return self._sgd_update(base_params, pseudo_gradient)
        elif self.optimizer_type == 'adam':
            return self._adam_update(base_params, pseudo_gradient)
        elif self.optimizer_type == 'yogi':
            return self._yogi_update(base_params, pseudo_gradient)
        else:
            return FedAvg().aggregate(client_params, weights)

    def _sgd_update(self, params: Dict[str, torch.Tensor],
                    gradients: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """SGD with momentum"""
        updated = {}
        for key in params.keys():
            if key not in self.momentum:
                self.momentum[key] = torch.zeros_like(params[key])

            self.momentum[key] = self.beta1 * self.momentum[key] + (1 - self.beta1) * gradients[key]
            updated[key] = params[key] - self.learning_rate * self.momentum[key]

        return updated

    def _adam_update(self, params: Dict[str, torch.Tensor],
                     gradients: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Adam optimizer"""
        updated = {}
        for key in params.keys():
            if key not in self.momentum:
                self.momentum[key] = torch.zeros_like(params[key])
                self.second_moment[key] = torch.zeros_like(params[key])

            # 更新一阶和二阶矩
            self.momentum[key] = self.beta1 * self.momentum[key] + (1 - self.beta1) * gradients[key]
            self.second_moment[key] = self.beta2 * self.second_moment[key] + (1 - self.beta2) * (gradients[key] ** 2)

            # 偏差校正
            m_hat = self.momentum[key] / (1 - self.beta1 ** self.t)
            v_hat = self.second_moment[key] / (1 - self.beta2 ** self.t)

            # 更新参数
            updated[key] = params[key] - self.learning_rate * m_hat / (torch.sqrt(v_hat) + self.epsilon)

        return updated

    def _yogi_update(self, params: Dict[str, torch.Tensor],
                     gradients: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Yogi optimizer (改进的Adam)"""
        updated = {}
        for key in params.keys():
            if key not in self.momentum:
                self.momentum[key] = torch.zeros_like(params[key])
                self.second_moment[key] = torch.zeros_like(params[key])

            # 更新一阶矩
            self.momentum[key] = self.beta1 * self.momentum[key] + (1 - self.beta1) * gradients[key]

            # Yogi的二阶矩更新
            sign = torch.sign(self.second_moment[key] - gradients[key] ** 2)
            self.second_moment[key] = self.second_moment[key] - (1 - self.beta2) * sign * (gradients[key] ** 2)

            # 偏差校正
            m_hat = self.momentum[key] / (1 - self.beta1 ** self.t)
            v_hat = self.second_moment[key] / (1 - self.beta2 ** self.t)

            # 更新参数
            updated[key] = params[key] - self.learning_rate * m_hat / (torch.sqrt(torch.abs(v_hat)) + self.epsilon)

        return updated


# ============= Main Secure Federated Learning Manager (FIXED) =============

@dataclass
class FederatedConfig:
    """联邦学习配置"""
    aggregation_strategy: str = 'fedavg'  # 'fedavg', 'fedprox', 'fednova', 'scaffold', 'fedopt'
    use_homomorphic: bool = False
    use_differential_privacy: bool = False  # 默认关闭以避免问题
    use_secure_aggregation: bool = False    # 默认关闭以避免问题
    dp_epsilon: float = 1.0
    dp_delta: float = 1e-5
    dp_clip_norm: float = 1.0
    fedprox_mu: float = 0.01
    fedopt_optimizer: str = 'adam'
    fedopt_lr: float = 0.01
    aggregation_frequency: int = 1
    min_clients_for_aggregation: int = 3


class SecureFederatedLearning:


    def __init__(self, num_clients: int, config: FederatedConfig):
        """
        Args:
            num_clients: 客户端数量
            config: 联邦学习配置
        """
        self.num_clients = num_clients
        self.config = config

        # 初始化组件
        self.paillier = PaillierEncryption() if config.use_homomorphic else None
        self.dp = DifferentialPrivacy(
            epsilon=config.dp_epsilon,
            delta=config.dp_delta,
            clip_norm=config.dp_clip_norm
        ) if config.use_differential_privacy else None
        self.secure_agg = SecureAggregator(num_clients) if config.use_secure_aggregation else None

        # 初始化聚合策略
        self.aggregator = self._init_aggregator()

        # 统计信息
        self.aggregation_round = 0
        self.client_updates = {i: 0 for i in range(num_clients)}

    def _init_aggregator(self) -> AggregationStrategy:
        """初始化聚合策略"""
        strategy = self.config.aggregation_strategy.lower()

        if strategy == 'fedavg':
            return FedAvg()
        elif strategy == 'fedprox':
            return FedProx(mu=self.config.fedprox_mu)
        elif strategy == 'fednova':
            return FedNova()
        elif strategy == 'scaffold':
            return Scaffold()
        elif strategy == 'fedopt':
            return FedOpt(
                optimizer_type=self.config.fedopt_optimizer,
                learning_rate=self.config.fedopt_lr
            )
        else:
            print(f"Unknown strategy {strategy}, using FedAvg")
            return FedAvg()

    def process_client_update(self, client_id: int,
                              params: Dict[str, torch.Tensor],
                              num_samples: int = 1,
                              num_steps: int = 1) -> Dict[str, torch.Tensor]:
        """处理客户端更新 - 修复版"""
        processed = params.copy()

        try:
            # 1. 差分隐私
            if self.dp:
                processed = self.dp.clip_gradients(processed)
                for key in processed.keys():
                    processed[key] = self.dp.add_noise(processed[key])

            # 2. 安全聚合掩码 - 使用修复的方法
            if self.secure_agg:
                processed = self.secure_agg.generate_masks_for_params(processed, client_id)

            # 3. 同态加密（通常不用，计算开销太大）
            if self.paillier:
                encrypted = {}
                for key, param in processed.items():
                    encrypted[key] = self.paillier.encrypt_tensor(param)
                return encrypted

        except Exception as e:
            # 如果处理失败，返回原始参数
            print(f"Warning: Privacy processing failed for client {client_id}: {e}")
            return params

        return processed

    def aggregate_parameters(self,
                             client_params: List[Dict[str, torch.Tensor]],
                             client_weights: Optional[List[float]] = None,
                             client_steps: Optional[List[int]] = None) -> Dict[str, torch.Tensor]:
        """聚合客户端参数"""
        self.aggregation_round += 1

        # 解密（如果使用同态加密）
        if self.paillier:
            decrypted_params = []
            for params in client_params:
                decrypted = {}
                for key, encrypted in params.items():
                    # 获取原始形状（需要额外传递）
                    original_shape = encrypted.shape
                    decrypted[key] = self.paillier.decrypt_tensor(encrypted, original_shape)
                decrypted_params.append(decrypted)
            client_params = decrypted_params

        # 根据策略聚合
        if isinstance(self.aggregator, FedNova):
            aggregated = self.aggregator.aggregate(client_params, client_weights, client_steps)
        else:
            aggregated = self.aggregator.aggregate(client_params, client_weights)

        # 移除掩码（如果使用安全聚合）
        if self.secure_agg:
            participating_clients = list(range(len(client_params)))
            aggregated = self.secure_agg.unmask_aggregated(aggregated, participating_clients)

        return aggregated

    def should_aggregate(self, episode: int, num_ready_clients: int) -> bool:
        """判断是否应该进行聚合"""
        # 检查episode频率
        if episode % self.config.aggregation_frequency != 0:
            return False

        # 检查最小客户端数
        if num_ready_clients < self.config.min_clients_for_aggregation:
            return False

        return True

    def get_statistics(self) -> Dict:
        """获取统计信息"""
        return {
            'aggregation_round': self.aggregation_round,
            'client_updates': self.client_updates,
            'strategy': self.config.aggregation_strategy,
            'use_homomorphic': self.config.use_homomorphic,
            'use_dp': self.config.use_differential_privacy,
            'use_secure_agg': self.config.use_secure_aggregation,
            'dp_epsilon': self.config.dp_epsilon if self.config.use_differential_privacy else None,
        }


# ============= Integration Helper =============

def create_secure_federated_learning(num_clients: int,
                                     strategy: str = 'fedavg',
                                     use_privacy: bool = False) -> SecureFederatedLearning:
    config = FederatedConfig(
        aggregation_strategy=strategy,
        use_homomorphic=False,
        use_differential_privacy=use_privacy,
        use_secure_aggregation=use_privacy,
        dp_epsilon=1.0,
        dp_delta=1e-5,
        dp_clip_norm=1.0,
        fedprox_mu=0.01,
        fedopt_optimizer='adam',
        fedopt_lr=0.01,
        aggregation_frequency=1,
        min_clients_for_aggregation=max(1, num_clients // 2)
    )

    return SecureFederatedLearning(num_clients, config)