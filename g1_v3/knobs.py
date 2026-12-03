"""Todos os números da v3, num lugar só (A2 do plano; contrato em §6.2).

Regra do pacote: nenhum número solto no meio do código. Um treino tem de ser
reproduzível por `git diff` deste arquivo.

⚠ MÓDULO PURO: importa só `dataclasses`, `math`, `pathlib`, `re` e `numpy`. Nunca torch, mjlab nem
mujoco (plano §1.5). O sim do real e o robô carregam este arquivo por caminho, sem o
pacote (PD-43); por isso ele não importa outros módulos do g1_v3 nem do g1_limpo.

Os valores foram TRANSCRITOS da §6.2 do plano, da spec (`specs/g1-v3.md`), da interface
com o robô real (`specs/g1-v3-interface-real.md`) e dos `knobs.py` do g1_limpo. Cada campo
traz a fonte na linha. Campo `None` quer dizer "sai da Parte 0" (item indicado na fonte);
o `env_cfg.make_env_cfg` faz `assert` de que nenhum `None` chega ao cfg (§11, D10).

Pares `(início, refino)`: o valor do degrau d do refino é início + (fim − início)·d/5
(plano §6.9). Quem lê o par escolhe o índice pelo degrau.

`DR` (plano §6.8) e `Refino` (§6.9) estão no fim das classes; o `Refino` aponta para os
pares das outras seções pelo nome do campo do `Knobs` (em minúsculo).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ordem dos motores do SDK = ordem do MJCF (I §2.2)
JUNTAS = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
TAREFAS = ("ANDAR", "PEGAR", "CARREGAR", "BOTAR", "REORIENTAR", "LEVANTAR")  # one-hot (I §2.2)
FATIAS = ("ANDAR", "B", "C")  # fatias do currículo (§6.2)
ALVOS = ("P0", "P1", "P2", "P3", "B1", "B3")  # índice 0..5; −1 = nenhum; B1 = pousar e soltar, B3 = a volta à pose de pé
# Sentinela "nunca reamostra" (plano §1.5, D14 R6): passos de atraso sem reamostra. Uma só, para o
# lag sorteado no reset ficar no episódio inteiro. Não é número de treino, é o valor "infinito" do mjlab.
NUNCA = 10**9


@dataclass(frozen=True)
class Contrato:  # I §2, §3; S §6.3, §19.1
    escala_acao: float = 0.25  # I §3: q* = q_de_pé + 0,25·a; S §6.3
    escala_acao_punho: float = 0.075  # 11/11 (§4.1): punho com 0,25 pedia 10 N·m com limite de 5
    dt_fisica: float = 0.005  # I §3: passo de física 5 ms; S §19
    decimacao: int = 4  # I §3: passo da política 0,02 s
    historico: int = 5  # I §2.1: histórico por bloco
    # (nome, canais por passo, escala, histórico) na ordem do vetor do ator
    blocos_ator: tuple = (  # I §2.1 (1 457 números; 16/11, T4: o `fase` entra depois do `comando`, 1 447 antes)
        ("giro_base", 3, 0.2, 5), ("gravidade", 3, 1.0, 5),
        ("comando", 3, 1.0, 5), ("fase", 2, 1.0, 5), ("juntas", 29, 1.0, 5),
        ("vel_juntas", 29, 0.05, 5), ("acao", 29, 1.0, 5),
        ("tarefa", 6, 1.0, 5), ("caixa", 11, 1.0, 5), ("mapa", 882, 1.0, 0),
    )
    # (regex das juntas, kp, kd): I §3; UNITREE_G1_29DOF_CFG, commit 4960b84
    pd: tuple = (
        (r".*_hip_pitch_joint", 100.0, 2.0), (r".*_hip_yaw_joint", 100.0, 2.0),
        (r".*_hip_roll_joint", 100.0, 2.0), (r".*_knee_joint", 150.0, 4.0),
        (r".*_ankle_(pitch|roll)_joint", 40.0, 2.0), (r"waist_yaw_joint", 200.0, 5.0),
        (r"waist_(roll|pitch)_joint", 40.0, 5.0),
        (r".*_(shoulder_.*|elbow|wrist_roll)_joint", 40.0, 1.0),
        (r".*_wrist_(pitch|yaw)_joint", 40.0, 1.0),
    )
    referencias: str = "g1_v3/dados/referencias.npz"  # A3; relativo à raiz do repo


@dataclass(frozen=True)
class Cena:  # S §11.2, §12; PD-9, PD-46, PD-47; g1_limpo/knobs.py Cena e Nivel (cópia)
    caixa_meia_faixa: tuple = (0.07, 0.13)  # S §12: meia aresta da caixa (DR de tamanho)
    caixa_n_variantes: int = 8  # g1_limpo/knobs.py:31; S §12
    caixa_massa_base: float = 1.0  # S §11.2
    pad_atrito: tuple = (1.0, 0.02, 0.001)  # g1_limpo/cena.py:245 (atrito dos pads de palma)
    caixa_priority: int = 0  # PD-46
    caixa_atrito: tuple = (0.3, 0.02, 0.001)  # PD-46
    robo_atrito: tuple = (0.3, 0.02, 0.001)  # PD-46
    destino_borda: float = 0.15  # PD-47: borda da laje de destino (m)
    destino_jitter_y: float = 0.10  # PD-47: jitter em y do destino (m)
    destino_giro_max_graus: float = 10.0  # PD-47: giro máximo do destino
    grupo_mobilia: int = 1  # PD-9: grupo de geoms da mobília (1; g1_limpo usa 2)
    prateleira_meia_xy: float = 0.30  # g1_limpo/knobs.py Cena (cópia)
    prateleira_meia_z: float = 0.02  # g1_limpo/knobs.py Cena (cópia)
    prateleira_atrito: tuple = (1.0, 0.02, 0.001)  # g1_limpo/knobs.py Cena (cópia)
    prateleira_rgba: tuple = (0.5, 0.5, 0.55, 1.0)  # g1_limpo/knobs.py Cena (cópia)
    prateleira_condim: int = 3  # g1_limpo/knobs.py Cena (cópia)
    prateleira_xy: tuple = (0.50, 0.00)  # g1_limpo/knobs.py Cena (cópia)
    prateleira_topo_teto: float = 0.55  # g1_limpo/knobs.py Cena (cópia)
    caixa_xy: tuple = (0.32, 0.00)  # g1_limpo/knobs.py Cena (cópia)
    caixa_jitter_y: tuple = (-0.18, 0.18)  # g1_limpo/knobs.py Cena (cópia)
    # ⚠ por nível do PEGAR e do BOTAR (5 valores, índice = nível): o jitter em x aperta com o nível (g1_limpo/knobs.py Nivel:360)
    jitter_x_max: tuple = (0.20, 0.20, 0.20, 0.15, 0.08)
    # E11 S4: só z e yaw. O x e o y da base da pega vêm da `ref.recuo` ± `faixa_recuo` (eventos `_base_da_pega`)
    reset_base_manipula: tuple = (("z", (0.01, 0.05)), ("yaw", (-0.2, 0.2)))
    # D7 (29/10): reset da base no ANDAR, sobre a origem do terreno; rumo livre (plano §6.2)
    reset_base_andar: tuple = (("x", (-0.5, 0.5)), ("y", (-0.5, 0.5)), ("yaw", (-math.pi, math.pi)))
    # PD-46 (29/10: sai da cena.py): a laje tem priority 3, acima da caixa (0) e do robô (0; pés 1)
    prioridade_laje: int = 3
    # ⚠ cicatriz de 15/07 no g1_limpo: `elliptic` com `impratio=10` divergiu para NaN no reset
    njmax: int = 800  # g1_limpo/knobs.py:103; S §12 (L2)
    nconmax: int = 300  # g1_limpo/knobs.py:104; S §12 (L2)
    ccd_iterations: int = 50  # a base rough do mjlab usa 500; com nconmax=300 os buffers EPA do mujoco_warp passam de 32 GB de GPU. g1_limpo (base flat) usava 50.
    impratio: float = 1.0  # g1_limpo/knobs.py:105; S §12 (L2)
    cone: str = "pyramidal"  # g1_limpo/knobs.py:106; S §12 (L2)
    extent: float = 2.5  # g1_limpo/knobs.py:86
    # D14 M5: laje e caixa nascem `estaciona_z` acima do mundo (fase D); a fase E (`estaciona_cena`) usa o mesmo campo
    estaciona_z: float = 20.0
    caixa_condim: int = 3  # D14 R6: padrão do MuJoCo; g1_limpo/knobs.py Cena.caixa_condim


@dataclass(frozen=True)
class Comando:  # S §7, §11.2, §19
    # 24/11, T15: tetos finais da receita da Unitree (G1 29dof): frente 1,0, trás 0,5, lado 0,3 m/s, giro 0,5 rad/s. A tabela do
    # CARREGAR (5 níveis) termina neles; o ANDAR sobe de `andar_*inicio` a eles
    frente_tetos: tuple = (0.4, 0.55, 0.7, 0.85, 1.0)  # S §11.2: tetos para a frente do CARREGAR (m/s); o último é o final do ANDAR também
    tras_teto_max: float = 0.5  # 24/11, T15: teto para trás (m/s)
    lado_teto_max: float = 0.3  # 24/11, T15: teto de lado (m/s)
    giro_tetos: tuple = (0.3, 0.4, 0.5, 0.5)  # S §11.2: tetos de giro do CARREGAR (rad/s); o último é o final do ANDAR também
    piso_velocidade: float = 0.25  # S §11.2: "entre 0,25 e o teto"
    piso_lado: float = 0.2  # 24/11, T15: o piso do lado (o teto do lado é 0,3)
    # 16/11, A: nível do ANDAR pela receita da Unitree; o sorteio é uniforme na faixa do nível (a célula `baixo` saiu)
    andar_inicio: float = 0.3  # 24/11, T15: teto inicial de frente e trás no ANDAR (m/s); o nível máximo é (1,0 − 0,3) / passo = 7
    andar_lado_inicio: float = 0.2  # 24/11, T15: teto inicial do lado no ANDAR (m/s)
    andar_giro_inicio: float = 0.3  # 24/11, T15: teto inicial do giro no ANDAR (rad/s)
    giro_min: float = 0.1  # 24/11, T15: o giro sorteado no ANDAR é zero ou ≥ isto (rad/s); abaixo disso a razão ω̄/c_z é ruído
    linear_min: float = 0.1  # 24/11, T16: o linear sorteado no ANDAR é zero ou ‖c_xy‖ ≥ isto (m/s): com ‖c‖ ≤ `limiar_marcha` o relógio fica parado e o g ≈ 1 pagaria a velocidade sem marcha
    andar_passo: float = 0.1  # 16/11, A2: quanto cada nível soma aos tetos do ANDAR (o passo da Unitree)
    andar_parado: float = 0.10  # 16/11, A3 (P4): fração dos sorteios do ANDAR com comando zero; o ANDAR precisa parar e esperar
    tau_fracao: float = 0.4  # 24/11, T15: τ do filtro exponencial (s) da velocidade da base na fração entregue e, na T16, do acerto do relógio dos dois pés (q̄, que dá o g do rastreio); um ciclo de marcha dura 0,8 s
    reamostra_s: tuple = (3.0, 8.0)  # S §7: intervalo de reamostra do comando (s)
    limiar_canal: float = 0.02  # S §19, conflito 5: canal "sem comando" abaixo disto
    fase_apoio: float = 0.55  # 13/11, M4: fração do ciclo com o pé no chão (`feet_gait` do unitree_rl_lab)
    periodo_marcha: float = 0.8  # 16/11, R: período fixo do relógio de marcha (s), o `feet_gait` da Unitree
    limiar_marcha: float = 0.1  # 16/11, R: ‖comando‖ acima do qual o relógio paga (o 0,1 do `feet_gait`)
    deriva_pos_m: float = 0.10  # PD-15: deriva da âncora de posição (m)
    deriva_pos_inicio: float = 0.25  # 11/11 (§2): o limite DESCE de 0,25 m (restricao 0) a deriva_pos_m (restricao 1)
    deriva_rumo_rad: float = 0.25  # PD-15: deriva da âncora de rumo (rad)
    ancora_s: float = 1.5  # PD-15: tempo da âncora (s)
    razao_portao: float = 0.50  # S §11.3: razão de deslocamento para o sucesso
    pedido_min_segmento: float = 0.5  # g1_limpo/comando.py:2507: duração mínima do segmento (s)
    terreno_v_max: float = 1.0  # PD-12: célula terreno usa o reto do nível (m/s)
    incl_max_terreno_graus: float = 15.0  # G3; S §11.3: a caixa a ≤ 15° em todo passo do CARREGAR no terreno


@dataclass(frozen=True)
class Cadeia:  # S §7
    espera_s: tuple = (0.5, 1.0)  # S §7: espera entre trechos (s)
    carregar_b_s: tuple = (4.0, 7.0)  # S §7: duração do CARREGAR de B (s)
    carregar_c_s: tuple = (0.5, 1.0)  # S §7: duração do CARREGAR de C (s)
    andar_final_s: float = 1.5  # S §7: ANDAR final (s)
    atraso_pegar_s: tuple = (0.0, 1.0)  # S §7: atraso antes do PEGAR (s)
    atraso_botar_s: tuple = (0.0, 1.5)  # S §7: atraso antes do BOTAR (s)
    episodio_s: float = 20.0  # S §7: duração do episódio (s)
    caixa_perdida_vira_andar: bool = True  # PD-27: caixa perdida vira ANDAR


@dataclass(frozen=True)
class Detector:  # I §4.2; PD-26 (13/11, M6: o treino só lê as tolerâncias, que o B3 usa; o resto é do `pilota_v3.py`)
    tol_pelve: float = 0.03  # I §4.2: tolerância da pelve (m)
    tol_tronco_graus: float = 5.0  # I §4.2: tolerância do tronco (graus)
    tol_palma: float = 0.05  # I §4.2: tolerância das palmas (m)
    estavel_s: float = 0.5  # I §4.2: janela de estabilidade (s)
    juntas_paradas: float = 0.2  # I §4.2; PD-26: limiar de juntas paradas (|q̇| médio)


@dataclass(frozen=True)
class Alvos:  # S §8.2; PD-23
    p0_frente: float = 0.05  # S §8.2: P0, avanço à frente da caixa (m)
    # 18/11, T11a: o sítio da palma à face da caixa COM A ALMOFADA ENCOSTADA = `cena._PALM_DZ + cena._PAD_HALF[1]`.
    # Era 0,035, a distância em que a cápsula do punho encostava (`g1_limpo/ik/gera_botar.py`), e a almofada não tocava
    palma_face: float = 0.045  # S §8.2: sítio da palma à face da caixa, almofada encostada (m)
    folga_p1: float = 0.02  # 18/11, T11a: folga da almofada à face no P0 e no P1, ao lado da caixa e sem tocar (m)
    # 18/11, T10: o P2 fechava com um passo de toque; no model_9150 só 1 % dos envs tinha as duas palmas na caixa no 1º
    # passo do P3. O fecho exige o contato das duas palmas por tempo_p2
    tempo_p2: float = 0.3  # tempo de permanência em P2 (s)
    tol_palma: float = 0.03  # S §8.2: tolerância da palma (m)
    # 23/11, T14: o P3 e o P4 viram o P3 (erguer e levar ao ponto de transporte). O fecho é a pose final do g1_limpo: a caixa
    # subiu, está no ponto, a pelve no lugar e fora da laje, por tempo_p3
    subida_min_p3: float = 0.03  # subida mínima da caixa desde a pega (m)
    tol_transporte_p3: float = 0.05  # S §8.2: tolerância da caixa ao ponto de transporte (m)
    tol_pelve_p3: float = 0.03  # S §8.2: tolerância da pelve (m)
    tempo_p3: float = 0.5  # S §8.2: tempo de permanência na pose final do P3 (s)
    # 03/12, T28: o B1 é "pousar e soltar": levar ao destino, apoiar e abrir as palmas num fecho só. A zona nunca afrouxa `apoio_b1_mg`
    raio_b1: float = 0.10  # S §8.2: raio da caixa ao ponto de soltura (m)
    apoio_b1_mg: float = 0.8  # S §8.2: fração do peso no apoio do B1
    v_ref_b1: float = 0.10  # 03/12, T28: escala da velocidade da caixa no d do B1, adimensional como o do B3 (m/s)
    tempo_b1: float = 0.3  # S §8.2: tempo de permanência no B1 (s)
    v_parada: float = 0.05  # PD-39: caixa parada no B1, ‖v_caixa‖ abaixo disto (m/s)
    afasta_b1: float = 0.05  # S §8.2: afastamento das palmas da face no B1 (m); o alvo das palmas se afasta com o apoio (s = apoio/peso); no d do B1 as palmas entram na escala 2·afasta_b1
    palma_z_frac: float = 0.5  # 03/12, T28: z do alvo das palmas = palma_z_frac · a acima do centro da caixa (P0, P1, P2 e B1); a pega acima do CoM estabiliza a caixa pendurada
    tol_pelve_b3: float = Detector.tol_pelve  # S §8.2; I §4.2: a mesma tolerância do detector (m)
    tol_tronco_b3_graus: float = Detector.tol_tronco_graus  # S §8.2; I §4.2: a mesma do detector (graus)
    tol_palmas_b3: float = Detector.tol_palma  # 13/11, A9: as mãos ao lado do tronco no B3 (§4.5), a tolerância de 5 cm do detector (m)
    tempo_b3: float = 0.5  # S §8.2: tempo de permanência no B3 (s)
    z_transporte: float = 0.90  # S §8.2: altura de transporte sobre o chão local (m); PD-21
    incl_inicio_graus: float = 30.0  # S §8.2, §9.1: inclinação inicial da caixa (graus)
    incl_fim_graus: float = 15.0  # S §8.2, §9.1: inclinação final da caixa (graus)
    escala_incl_graus: float = 45.0  # 03/12, T28: θ do fator de inclinação 1 − tanh(incl/θ): vale 1 em 0° e cai sem platô (graus)
    # 20/11, T13: o σ do alvo métrico tem piso por etapa (P0..P3, B1, B3; m), em vez de 1 cm para todas (E3: σ = 0 daria NaN no núcleo).
    # No P2 o σ medido na abertura tem p50 de 2,4 cm e o Φ caía a ~0,1 com a caixa segura a 6,5 cm do centro da face. O B1 (03/12, T28) e o B3
    # são adimensionais: o piso do B1 é 1 (um raio de erro) e o do B3 é 0
    sigma_min_etapa: tuple = (0.05, 0.05, 0.08, 0.20, 1.0, 0.0)
    # 20/11, T13: zona do fecho por etapa: (etapa, campo, largo). O valor final é o campo de mesmo nome acima; z = 1 usa o largo e z = 0 o
    # final (`final + z·(largo − final)`). Só o fecho (`ok_agora_*`), o tempo de permanência e a qualidade do CARREGAR leem o efetivo
    zona: tuple = (
        ("P0", "tol_palma", 0.05), ("P1", "tol_palma", 0.05),  # 20/11, T13: a palma na pose da pega, 5 cm em vez de 3
        ("P2", "tempo_p2", 0.2),  # 20/11, T13: contato das duas palmas por 0,2 s em vez de 0,3
        ("P3", "subida_min_p3", 0.01), ("P3", "tol_transporte_p3", 0.20), ("P3", "tol_pelve_p3", 0.10),  # 23/11, T14: a caixa a 17 cm do ponto (p50) cobre a maioria das visitas com 20 cm
        ("P3", "tempo_p3", 0.2),
        ("B1", "raio_b1", 0.20), ("B1", "tempo_b1", 0.1),  # 23/11, T14: o apoio_b1_mg não entra: a zona não afrouxa o peso
        ("B1", "afasta_b1", 0.02),  # 20/11, T13: afastamento de 2 cm em vez de 5
        ("B3", "tol_pelve_b3", 2 * Detector.tol_pelve), ("B3", "tol_tronco_b3_graus", 2 * Detector.tol_tronco_graus),
        ("B3", "tol_palmas_b3", 2 * Detector.tol_palma), ("B3", "tempo_b3", 0.2),  # 20/11, T13: o dobro das tolerâncias do detector
    )
    largura_tanh: float = 2.0  # 10/11: Φ = 1 − tanh(d / (largura·σ)); com 2, Φ(σ) = 0,54 e o ganho/custo por cm no P1 fica ≥ 1 até ~40 cm
    desloc_p0p2_frac: float = 1.0  # S §8.2; PD-23: deslocamento P0–P2, × meia aresta
    delta_p0p2_frac: float = 0.5  # S §8.2; PD-23: tolerância P0–P2, × meia aresta
    desloc_b2b4: float = 0.02  # S §8.2; PD-23: deslocamento do B3 desde o ponto de apoio (m); o nome é antigo (B2–B4)
    delta_b2b4: float = 0.06  # 13/11, A5: com 0,02 o portão do Φ ia a 0 com 4 cm de arrasto; S §8.2; PD-23: tolerância do B3 (m)
    faixa_tronco_graus: float = 15.0  # S §8.2: faixa do tronco (graus)
    faixa_recuo: float = 0.08  # S §8.2: faixa do recuo (m)
    faixa_com: float = 0.03  # S §8.2: faixa do centro de massa (m)
    delta_tronco_graus: float = 15.0  # PD-23: tolerância do tronco (graus)
    delta_recuo: float = 0.30  # PD-23; 09/11: 0,08 zerava o Φ em 35 % dos passos no P0 (|recuo − ref| > 0,16 m); 0,30 mantém gradiente em toda a faixa
    delta_com: float = 0.03  # PD-23: tolerância do centro de massa (m)


@dataclass(frozen=True)
class Recompensa:  # S §9.1–9.4, §10, §11.4, §19; PD-45, PD-49
    rastreio_linear: float = 2.0  # 24/11, T15: a tenda da fração entregue paga ≥ 0 (parado vale 0); o Isaac Lab usa 2,0 no G1
    rastreio_angular: float = 1.0  # 24/11, T15: idem
    sigma_rastreio: float = 0.5  # S §19: σ do rastreio (receita da Unitree)
    piso_rastreio: float = -1.0  # S §19, conflito 5: piso do rastreio normalizado; 16/11, T3: só o sinal de progresso do CARREGAR (M5) o usa
    # ⚠ σ₀ do canal sem comando (dono, 15/10). Com σ 0,5, deslizar a 0,05 m/s custava 0,01.
    sigma_zero_lin: float = 0.10  # PD-49: σ₀ do linear sem comando (m/s); 16/11, T3: só o sinal de progresso do CARREGAR (M5) o usa
    sigma_zero_ang: float = 0.15  # PD-49: σ₀ do giro sem comando (rad/s); 16/11, T3: só o sinal de progresso do CARREGAR (M5) o usa
    sigma_zero_ang_inicio: float = 0.5  # 11/11 (§2): o σ₀ DESCE de 0,5 (restricao 0) a sigma_zero_ang (restricao 1); 16/11, T3: só o sinal de progresso do CARREGAR (M5) o usa
    passo: float = 0.5  # 16/11, R: peso do `feet_gait` da Unitree (até 1,0/s nos dois pés); era 1,3 por pé
    piso_avanco: float = 0.25  # 27/11, T19: fração do `passo` e do `altura_pe` que paga sem avanço, no nível máximo do ANDAR (o nível 0 paga 1,0). Com 0 uma corrida do zero nasce morta: `passo` → `g_marcha` → rastreio dependeriam um do outro
    alto_sola: float = 0.05  # m; a origem dos raios do sensor `sola` fica isto acima da face de baixo da sola, na direção dela
    tol_sola: float = 0.005  # m; um raio da sola conta como apoiado se a folga da sola ao terreno, na direção da sola, fica abaixo disto (o `passo` vale × a fração apoiada)
    L_min: float = 0.20  # S §19, conflito 6: comprimento mínimo do passo (m); 13/11, M4: o treino não lê; só `parte0/item8_passo.py`
    fator_T: tuple = (0.8, 1.4)  # S §19, conflito 6: faixa de L_alvo em × |v|; 13/11, M4: o treino não lê; só `parte0/item8_passo.py`
    vivo: float = 1.0  # S §9.2: peso do "vivo" (zero depois da caixa perdida); 11/11: era 0,15, a recompensa do início paga ficar de pé (§1)
    altura_pe: float = 1.0  # S §9.2: peso da altura do pé; foot_clearance_reward (unitree_rl_lab)
    alvo_pe: float = 0.12  # S §9.2: altura alvo do pé (m); foot_clearance_reward. 27/11, T20 §11.2: 0,10 → 0,12; o sensor mede o tornozelo, a 3,5 cm do chão no apoio
    adiante_pe: float = 0.10  # 02/12, T26: m; o sensor `altura_pes` olha isto à frente da ponta do pé, para o alvo valer sobre o degrau de cima (sem isso a ponta bate no espelho e o termo paga ~6 % com a sola a 17 cm)
    std_pe: float = 0.0025  # S §9.2: divide o erro AO QUADRADO, então é σ² (m²): σ = 5 cm. 25/11, T17: era 0,05 (σ ≈ 22 cm), e o pé a 5 cm pagava 0,96 contra 1,0 a 10 cm; a política tirava o pé do chão jogando o tronco para o lado, de perna reta (model_1900: roll 14° contra 6°, joelho no balanço 19–25° contra 71–74° do model_14000)
    tanh_pe: float = 2.0  # S §9.2: escala tanh da altura do pé; foot_clearance_reward
    escorrego: float = -0.2  # S §9.2: peso do escorregão do pé (receita da Unitree)
    vz: float = -2.0  # S §9.2: peso da velocidade vertical da base
    giro_xy: float = -0.05  # S §9.2: peso do giro em x e y
    vel_junta: float = -0.001  # S §9.2: peso da velocidade de junta
    acel_junta: float = -5e-8  # S §9.2 ÷5 (poc1, 05/11): −2,5e-7 dava 28% do negativo; o passo custava −0,036 ≈ a queda (−4) descontada
    taxa_acao: float = -0.01  # 13/11, M2: o par da corrida que formou marcha (12/11), com `entropy_coef` 0,001; −0,10 (unico3) não saiu do nível 0
    energia: float = -2e-5  # S §9.2: peso da energia
    estilo_inicio: float = 0.25  # 11/11 (§2): fator dos termos de estilo no início; sobe a 1. 27/11, T20: os três desvios do ANDAR não o usam (peso cheio desde a it 0)
    # ⚠ limite mole 95% pelo dono (08/10); a receita da Unitree usa 90%; a IK fica a 90%
    limite_junta: float = -5.0  # S §9.2: peso do limite de junta
    limite_mole: float = 0.95  # S §9.2, §6.5: fração do curso onde a rampa começa
    postura_bracos: float = 1.5  # T21: peso do prêmio da postura dos braços (positivo); troca a multa L1 `desvio_bracos` de −0,1
    sigma_bracos: float = 0.25  # T21: σ do prêmio em rad, igual nas 14 juntas; com o braço a ~0,2 rad por junta o σ 0,15 do fabricante dava valor 0,09 e derivada 0,04/rad
    desvio_cintura: float = -1.0  # S §9.2: peso do desvio da cintura
    desvio_quadril: float = -1.0  # S §9.2: peso do desvio de hip_roll e hip_yaw
    tronco_plano: float = -20.0  # S §9.2: peso do tronco plano. 25/11, T18: era −5; com o pé pago pela T17, o model_2950 ergueu o pé inclinando mais o tronco para o lado (roll 14° → 18°, joelho igual), porque ±9° de roll custavam 0,07/s contra +0,4/s do pé. Com −20 custam ~0,27/s; a inclinação do model_14000 (~6°) custa ~0,06/s
    altura_base: float = -10.0  # S §9.2: peso da altura da base
    alvo_base: float = 0.78  # S §9.2: altura alvo da base (m)
    cerca_sola: float = -0.05475  # S §9.3; PD-30; escada medida 09/11 (−0,5·G ÷ média, G = 1,406/s); D4
    cerca_giro: float = -0.03965  # S §9.3; PD-30; escada medida 09/11 (−0,5·G ÷ média, G = 1,406/s); D4
    cerca_tronco: float = -0.04596  # S §9.3; PD-30; escada medida 09/11 (−0,5·G ÷ média, G = 1,406/s); D4
    cerca_com: float = -22.09035  # S §9.3; PD-30; escada medida 09/11 (−0,5·G ÷ média, G = 1,406/s); D4
    cerca_torque: float = -0.29615  # S §9.3; PD-30; escada medida 09/11 (−0,5·G ÷ média, G = 1,406/s); D4
    cerca_pelve: float = -4.45279  # S §9.3; PD-30; escada medida 09/11 (−0,5·G ÷ média, G = 1,406/s); D4
    cerca_recuo: float = -10.39719  # S §9.3; PD-30; escada medida 09/11 (−0,5·G ÷ média, G = 1,406/s); D4
    lim_sola_graus: float = 5.0  # S §9.3: limite da sola (graus)
    lim_giro_graus: float = 30.0  # S §9.3: limite do giro (graus)
    lim_tronco_graus: float = 15.0  # S §9.3: limite do tronco (graus)
    lim_com: float = 0.03  # S §9.3: limite do centro de massa (m)
    lim_torque: float = 0.8  # S §9.3: limite de torque (fração do τ_max)
    banda_torque: float = 0.2  # S §9.3: banda do torque (fração do τ_max)
    lim_pelve: float = 0.08  # S §9.3: limite da pelve (m)
    lim_recuo: float = 0.08  # S §9.3: limite do recuo (m)
    # Tabela por regex (cada junta casa UMA regex; ver test_knobs). Valores em N·m.
    tau_max: tuple = (  # S §9.3: joelho e hip_roll 139; hip_pitch, hip_yaw, waist_yaw 88; etc.
        (r".*knee_joint", 139.0), (r".*hip_roll_joint", 139.0),
        (r".*hip_(pitch|yaw)_joint", 88.0), (r"waist_yaw_joint", 88.0),
        (r"waist_(roll|pitch)_joint", 50.0), (r".*ankle_(pitch|roll)_joint", 50.0),
        (r".*_(shoulder_.*|elbow|wrist_roll)_joint", 25.0),
        (r".*_wrist_(pitch|yaw)_joint", 5.0),
    )
    pares_torque: tuple = (  # PD-45: pares de juntas com torque somado
        ("waist_pitch_joint", "waist_roll_joint"),
        ("left_ankle_pitch_joint", "left_ankle_roll_joint"),
        ("right_ankle_pitch_joint", "right_ankle_roll_joint"),
    )
    tau_par: float = 50.0  # PD-45: limite do torque somado dos pares
    contato_fora: float = -1.0  # S §9.2: peso do contato fora dos pés
    contato_fora_N: float = 1.0  # S §9.2: força do contato fora dos pés (N)
    tropeco_razao: float = 4.0  # 02/12, T26: o pé tropeça com a força horizontal acima disto × a vertical (critério do `feet_stumble` do Isaac Lab); conta no `contato_fora`
    contato_laje: float = -2.0  # S §9.2: peso do contato com a laje; g1_limpo/knobs.py Contato
    laje_joelho_N: tuple = (50.0, 10.0)  # S §9.2, §6.9: força (N) abaixo da qual a multa é zero; (início; refino); g1_limpo/knobs.py Contato
    laje_saturacao_N: float = 100.0  # S §9.2: força em que a multa satura; g1_limpo/knobs.py Contato
    freio: float = -6 / 29  # S §9.2, §11.4: peso do freio por degrau (−6/29 ≈ −0,207)
    freio_fator: float = 1.5  # S §9.2, §11.4
    # Regime do freio pelo total do comando (|v| + |ω|): parado abaixo do 1º, correndo a partir do 2º (g1_limpo
    # `velocidade_por_regime`; 29/10: saíram do literal do `freio`)
    freio_limiar_andar: float = 0.05
    freio_limiar_correr: float = 1.5
    # Tetos de velocidade por família de junta: (regex, rad/s). Cópia de g1_limpo/knobs.py Tarefa.
    vel_max_parado: tuple = (  # g1_limpo/knobs.py Tarefa:762-767 (vel_max_standing)
        (r".*hip_pitch.*", 1.5), (r".*hip_roll.*", 1.5), (r".*hip_yaw.*", 1.5),
        (r".*knee.*", 1.5), (r".*ankle_pitch.*", 1.5), (r".*ankle_roll.*", 1.5),
        (r".*waist_yaw.*", 1.5), (r".*waist_roll.*", 1.5), (r".*waist_pitch.*", 1.5),
        (r".*shoulder_pitch.*", 1.5), (r".*shoulder_roll.*", 1.5),
        (r".*shoulder_yaw.*", 1.5), (r".*elbow.*", 1.5), (r".*wrist.*", 1.0),
    )
    vel_max_andando: tuple = (  # g1_limpo/knobs.py Tarefa:778-784 (vel_max_walking)
        (r".*hip_pitch.*", 4.0), (r".*hip_roll.*", 5.0), (r".*hip_yaw.*", 4.0),
        (r".*knee.*", 6.5), (r".*ankle_pitch.*", 6.0), (r".*ankle_roll.*", 4.0),
        (r".*waist_yaw.*", 3.0), (r".*waist_roll.*", 5.0), (r".*waist_pitch.*", 2.5),
        (r".*shoulder_pitch.*", 3.0), (r".*shoulder_roll.*", 4.0),
        (r".*shoulder_yaw.*", 2.0), (r".*elbow.*", 3.0), (r".*wrist.*", 2.5),
    )
    vel_max_correndo: tuple = (  # g1_limpo/knobs.py Tarefa:785-791 (vel_max_running)
        (r".*hip_pitch.*", 5.0), (r".*hip_roll.*", 5.0), (r".*hip_yaw.*", 4.0),
        (r".*knee.*", 10.0), (r".*ankle_pitch.*", 9.0), (r".*ankle_roll.*", 4.0),
        (r".*waist_yaw.*", 3.0), (r".*waist_roll.*", 5.0), (r".*waist_pitch.*", 2.5),
        (r".*shoulder_pitch.*", 3.5), (r".*shoulder_roll.*", 4.5),
        (r".*shoulder_yaw.*", 2.5), (r".*elbow.*", 3.0), (r".*wrist.*", 2.5),
    )
    # 09/11: a desigualdade (1) da S §10 (queda > 20 s de reguladores no BOTAR) fica aberta de propósito: ela soma sem desconto, e com γ = 0,99 a 50 Hz o custo descontado é 1,44 ret < queda 6,0.
    # Renda por segundo (10/11): r = renda_etapa·etapa + renda_phi·Φ. O termo antigo (diferença de Φ + B_alvo) pagava um
    # valor fixo por avanço e não crescia com o tempo, enquanto os custos são por segundo: o robô parava na frente da caixa.
    # renda_phi: com o núcleo tanh, o ganho por cm fica ≥ 1,5 × o custo marginal de mover medido (0,44/s, model_6850)
    # em todo d ≤ σ quando σ ≤ 0,36 m; σ maior espalha o mesmo Φ por mais cm. renda_etapa = 2·renda_phi para o fecho
    # de cada etapa sempre subir a renda (proposta-renda-em-escada.md §3).
    renda_phi: float = 3.0
    renda_etapa: float = 6.0
    # 18/11, T10: conquistas mantidas (palmas nas faces e pega firme), somadas no P3 e no CARREGAR (T11b: e no P2; 03/12, T28: o B1 não paga conquistas; T14: a terceira, o peso nas mãos vezes a pega firme, só no P3 e depois do fecho do P3). Como portão, a
    # pega zerava o Φ inteiro com uma palma fora (model_9150: 71 a 78 % dos passos do P3 sem palma na caixa, Φ 0,03).
    # 03/12, T28: o B1 não paga conquistas, e a abertura do B3 paga mais que ele (30 + 3·0,54 > 24 + 3)
    renda_conquista: float = 2.0
    sigma_palmas: float = 0.08  # escala da distância das palmas às faces (m); q = 1 − tanh(d / (largura_tanh·σ)); sem medida
    # 13/11, M5: a renda da etapa (6·etapa·h) cai com τ = 3 s sem progresso do Φ; cada ganho de Φ sobre o melhor da etapa recarrega h
    # (5 × o ganho: 0,2 de Φ devolve h a 1). Sem isso a renda de 25/s no P3 parado pagava mais que fechar (renda congelada).
    tau_renda: float = 3.0
    recarga_renda: float = 5.0
    # 13/11, M5: qualidade larga da caixa no CARREGAR (m: x_lim e Δ da rampa): vale 1 até 5 cm e 0 a 30 cm do alvo de transporte;
    # sem ela, 30·h pagaria andar com a caixa torta (o núcleo estreito σ 0,05 m fica só no rastreio fino)
    qualidade_larga: tuple = (0.05, 0.25)
    # custos: negativos, o peso do cfg é este knob; o fator d/5 do degrau vale só para o `aperto` (30/10, P2; §6.9); a `sacudida` vale cheia
    sacudida: float = -0.05  # S §8.2, §11.5; Parte 0, item 15 (report §6); D7
    # caso 9 (30/10, dono): forma linear. Teto da (2b) por s: w < 0,53; a (1) dá 0,071 (parte0/saida/item3_escada.txt, registro histórico; o script saiu em 10/11).
    aperto: float = -0.05
    # norma (m/s², rad/s) do Δv e Δω por passo que vale 2 no p50 medido no 23250_topo004 (item 15). Provisória:
    # recalibrar na fase I pelo `Episodio/aceleracao_da_caixa` (30/10, P8, P10; a spec dizia 2,9 e 17)
    sacudida_norma: tuple = (5.04, 31.56)
    F_ref: float = 49.0  # S §8.2, §11.5: força de referência do aperto (N)
    # 11/11: o portão `maos` do Φ paga a firmeza da pega, tanh(min(F_esq, F_dir) / F_pega), com F_pega = margem_pega ·
    # m·g / (2μ) e μ = a borda de baixo de `DR.atrito_pad` (a conta do g1_limpo `_forca_ref`, com margem). Com o contato
    # contado (0, 1 ou 2), 1 N já pagava tudo: medido no model_9300, a palma mais fraca apertava 12 N (p50) no P4 antigo, 1,5 a 3×
    # o mínimo do atrito, e uma palma soltava em 0,2 s em 65 a 86 % dos passos. Com 2,5: F_pega = 20,4 N para 1 kg e
    # 102 N para 5 kg; o portão vale 0,53 a 12 N e 0,96 a 2·F_pega. O excesso de força é do `aperto`, pelo degrau.
    margem_pega: float = 2.5
    terminacao: float = -300.0  # S §10; 09/11: −300 para queda > perda_caixa 240 (escada medida)
    perda_caixa: float = 240.0  # S §10; 09/11: fecha "perda > volta" (86) e a (2a) (234) da escada medida; antes 28,0515
    sigma_pouso: tuple = (1.0, 0.35)  # S §9.1: σ do pouso (m/s), (início; refino)
    altura_pouso: float = 0.05  # S §9.1: altura do pouso (m), fator pleno abaixo dela
    altura_pouso_inicio: float = 0.10  # S §9.1; D3 da Parte 0 (dono, 29/10): o fator entra aos 0,10 m e fica pleno aos 0,05 m


@dataclass(frozen=True)
class Terminacao:  # S §10; g1_limpo/knobs.py Terminacao (cópia)
    incl_marcha: float = 0.8  # S §10: inclinação de marcha (rad)
    base_min: float = 0.20  # S §10: altura mínima da base (m)
    incl_manip_graus: float = 70.0  # S §10: inclinação na manipulação (graus)
    joelho_min: float = 0.05  # S §10; g1_limpo/knobs.py Terminacao: joelho_z_min (raio do joelho, m)
    caixa_folga_chao: float = 0.02  # g1_limpo/knobs.py Terminacao: folga do fundo da caixa ao chão (m)
    v_solta: float = 1.2  # g1_limpo/knobs.py Terminacao: velocidade relativa de caixa solta (m/s)
    chegada: tuple = (1.0, 0.25)  # S §10: (início; refino) da velocidade de chegada (m/s)
    hip_yaw_max: float = 1.0  # S §10: limite do hip_yaw (rad)
    batente_frac: float = 1.0  # S §10: fração do batente da tabela de juntas


@dataclass(frozen=True)
class Balanceador:  # S §11, §11.5; PD-12, PD-13
    piso_tarefa: float = 0.20  # S §11.1; PD-13: piso de fração por tarefa
    piso_sub: float = 0.10  # S §11.2; PD-13: piso de fração por subtarefa
    eps: float = 0.02  # S §11; PD-13: ε da fração de déficit
    portao: float = 0.75  # S §11.3: portão de sucesso da célula (as tarefas fora do ANDAR)
    portao_andar: float = 0.75  # 24/11, T15: era 0,80 (16/11, A4, o critério da Unitree). Quem entrega o pedido tira 0,79 a 0,875 pela variação entre segmentos (revisão de 24/11): com 0,80 o nível quase não sobe
    portao_andar_terreno: float = 0.50  # 24/11, T15: portão da célula `terreno` do ANDAR: a linha sobe com o robô a meia velocidade
    alfa: float = 0.05  # S §11; PD-13: taxa da EMA do sucesso
    iters_nivel: int = 50  # 16/11, A4 (P3, P8): iterações seguidas no portão para subir (nas 4 tarefas); ~1 episódio de 20 s
    nivel_abre_b: int = 5  # 16/11, B1 (P5): nível do ANDAR que abre a fatia B; no nível 5 a frente chega a 0,8 m/s (T15) e o arrasto já não cumpre o rastreio
    rampa_fatia_inicio: float = 0.05  # 11/11 (§5.3): teto da fração de uma fatia nova ao abrir
    rampa_fatia_passo: float = 0.02  # 11/11 (§5.3): quanto o teto da fatia sobe a cada rampa_fatia_its fechos
    rampa_fatia_its: int = 12  # 11/11 (§5.3): fechos de iteração por degrau da rampa da fatia
    iters_refino: int = 100  # S §11.5: iterações seguidas no portão para avançar o refino
    degraus: int = 5  # S §11.5: degraus do refino (0..5)
    passos_por_iteracao: int = 24  # D10: num_steps_per_env do rl_cfg(); guarda do termo v3 (D4)
    # 20/11, T13: zona adaptativa por etapa do PEGAR e do BOTAR. z em [0, 1] (1 = critério largo) sobe e desce pela taxa de fecho por visita
    zona_t_alvo: float = 0.6  # 20/11, T13: taxa de fecho por visita em que o z fica parado; acima aperta, abaixo afrouxa
    zona_ganho: float = 0.05  # 20/11, T13: k de z ← clip(z − k·(taxa − t_alvo), 0, 1), uma vez por N_min visitas
    zona_n_min: int = 200  # 20/11, T13: visitas encerradas da etapa para atualizar o z (taxa com ruído de ~3 % a 200)
    zona_t_visita: float = 8.0  # 20/11, T13: s desde a abertura da etapa; sem fecho até lá a visita conta falha
    zona_folga_cadeia: float = 0.2  # 20/11, T13: uma etapa não fica mais apertada que a anterior por mais que isto
    # 27/11, T19: linha de terreno do ANDAR por coluna, pela taxa de travessia (o molde da zona acima: `zona_t_alvo` é o alvo)
    linha_n_min: int = 50  # 27/11, T19: visitas da coluna para atualizar a linha (~2 episódios de ANDAR por coluna por iteração com 4096 envs: ~25 its; ruído da taxa ~7 %)
    linha_ganho: float = 2.5  # 27/11, T19: linha ← clip(linha + k·(taxa − `zona_t_alvo`)): taxa 1,0 sobe 1,0 linha; taxa 0 desce 1,5; taxa 0,6 fica
    nivel_abre_terreno: int = 2  # 27/11, T19 §13.1: nível do ANDAR em que a célula `terreno` dele abre (se as abertas passam no portão); o robô aprende a andar antes da escada. Simulação dos sorteios (T19 §13.10, 3,5 m): com 70 % da velocidade entregue, ele passa de 3,5 m em ~79 % das visitas (episódios que pedem ≥ 3,5 m) no nível 2, em ~55 % no nível 1 e em ~11 % no nível 0


@dataclass(frozen=True)
class Niveis:  # S §11.2
    pegar: tuple = ((0.55, 1), (0.45, 2), (0.30, 3), (0.15, 4), (0.04, 5))  # S §11.2: (topo h_k; massa m_k em kg) por nível 0..4
    botar: tuple = (0.55, 0.45, 0.30, 0.15, 0.04)  # S §11.2: topo por nível do BOTAR (m)
    topo_min_c: float = 0.30  # S §7; fatia C: o topo sorteado nunca fica abaixo disto (m), com o PEGAR no nível 4
    # 13/11, M3: subníveis do nível 0 do PEGAR e do BOTAR (laje alta primeiro); o último é o nível 0 de antes
    # 16/11: sai a laje de 0,75 m (no model_2200 a caixa se apoia nela no P4); ficam 0,65 e 0,55 m de topo
    subnivel_extra: tuple = (0.10, 0.0)  # 13/11, M3: m acima do topo do nível 0
    subnivel_longe: tuple = (0.10, 0.20)  # 13/11, M3: teto do `longe` do destino (m); o passo à frente cresce por subnível
    subnivel_jitter: tuple = (0.0, 1.0)  # 13/11, M3: fração da `faixa_recuo` na base da pega; sem jitter com a laje alta


@dataclass(frozen=True)
class Terreno:  # S §11.2, §12; PD-20
    linhas: int = 13  # PD-20; terrains/config.py: linhas do gerador de terreno
    tamanho: tuple = (8.0, 8.0)  # PD-20; terrains/config.py: tamanho de cada célula (m)
    # (tipo, teto em m): degrau, rampa e obstáculo (S §11.2); T19 §13.12: rampa 0,176 = tan 10° (derivado)
    tetos_andar: tuple = (("degrau", 0.20), ("rampa", 0.176), ("obstaculo", 0.15))
    # D1; ordem das colunas do gerador (o eventos lê daqui, sem importar a cena)
    colunas: tuple = ("plano", "escada", "escada_inv", "rampa", "rampa_inv", "escada_aleatoria",
                      "irregular", "obstaculos", "caixas")
    # (coluna, linha máxima de CARREGAR): PD-20; uma coluna tem plataforma de 2 m se e só se está aqui.
    # P3 (30/10): a escada aleatória sobe só até a linha 6 — o degrau dela é U(0; 0,20)·(0,5 + 0,5·t)
    # (primitive_terrains.py:1061), e na linha 9 passava de 0,15 m (até 0,175 m); na 6, 0,15 m (E §2).
    linha_max_carregar: tuple = (("escada", 9), ("escada_inv", 9), ("rampa", 9), ("rampa_inv", 9),
                                 ("escada_aleatoria", 6), ("obstaculos", 8), ("caixas", 7))
    plataforma: float = 2.0  # S §12: plataforma plana em volta da laje (m)
    dist_travessia: float = 3.5  # 27/11, T19 §13.10: o ANDAR de terreno atravessou se o robô passou desta distância da origem da célula (m); a escada tem topo central de 2,4 m e degraus de 1,2 a 3,0 m do centro (6 anéis de 0,30 m; o último em 3,0 m), e a borda plana da célula vai de 3,0 a 4,0 m: 3,5 m fica no meio dela
    linha_min: float = 1.0  # 30/11, T19 §13.11: piso da linha das colunas de terreno do ANDAR; na linha 0 a escada de blocos tem degrau 0 (meia altura 1e-6 m) e o piso fica de folha: o robô cai em 15 de 25 episódios na `escada` e 17 de 18 na `escada_inv`; na linha 1 (1,7 cm) a `escada` cai 1 de 15
    piso_coluna: float = 0.05  # 27/11, T19 §13.4: fração mínima de cada coluna nos episódios de terreno do ANDAR; a coluna vencida desce até aqui e não some, para o robô não esquecer o terreno
    laje_do_centro: float = 0.75  # G1; S §12: o centro da laje a 0,75 m do centro da plataforma (m)
    # D1 (29/10: sai da cena.py): border_width do gerador de terreno (m)
    borda: float = 20.0


@dataclass(frozen=True)
class Estimador:  # I §2.3; S §13; PD-11, PD-18
    taxa_hz: float = 30.0  # I §2.3: taxa da leitura da caixa (Hz)
    latencia_s: float = 0.033  # I §2.3; lidar_sim/sensores/tipos.py: atraso da leitura (s)
    idade_max: float = 2.0  # I §2.3: idade da leitura cortada (s)
    presa_margem: float = 0.05  # D1 (dono, 30/10): a última leitura está presa às palmas se |caixa − meio das palmas| < meia + presa_margem (m)
    fov_h_graus: float = 69.0  # PD-11: campo de visão horizontal da D435i (graus)
    fov_v_graus: float = 42.0  # PD-11: campo de visão vertical da D435i (graus)
    alcance: tuple = (0.28, 3.0)  # PD-11: alcance útil do depth (m); mínimo 0,28
    # (início, refino). ⚠ sigma_pos: início em metros, refino em FRAÇÃO da distância (2%)
    vies_meia: tuple = (0.005, 0.02)  # S §13 (dono, 15/10): viés da meia aresta (m); U[±] por episódio (P21d)
    vies_pos: tuple = (0.0, 0.02)  # 30/10, P21c: viés de posição da caixa (m), U[±] por episódio; 0 no início
    vies_alvo_botar_xy: tuple = (0.01, 0.05)  # S §13 (dono, 15/10): viés do alvo do BOTAR no plano (m); U[±] (P21d)
    vies_alvo_botar_z: tuple = (0.005, 0.03)  # S §13 (dono, 15/10): viés do alvo do BOTAR em z (m); U[±] (P21d)
    # viés de orientação (30/10, P21a, b): (mediana; p90) em graus do ângulo do viés do episódio, lognormal; e o σ
    # por eixo do rotvec do ruído de cada leitura (0 no início: o início fica igual ao de hoje)
    ori_graus: tuple = ((1.5, 2.5), (5.3, 15.3))
    ori_leitura_graus: tuple = (0.0, 1.0)
    # rajadas de perda (DR §3.5; 30/10, P21e): duração U (s) e taxa de abertura (1/s), (início; refino)
    rajada_s: tuple = (0.3, 1.0)
    rajada_taxa: tuple = (0.0, 0.035)
    pontos_visiveis_min: int = 3  # PD-11: pontos dos 9 necessários para ver a caixa
    sigma_pos: tuple = (0.005, 0.02)  # PD-18; S §13: σ da posição (m; refino: 2% da distância)
    perda: tuple = (0.005, 0.022)  # PD-18; S §13: probabilidade de perda da leitura (refino: 2,2%)
    deriva_odo: tuple = (0.002, 0.0075)  # PD-18; S §13: deriva da odometria (m/√m)
    deriva_rumo: tuple = (0.002, 0.005)  # PD-18: deriva do rumo (rad/√m)
    deriva_pos_giro: tuple = (0.004, 0.008)  # PD-18 (dono, 28/10): deriva de posição no giro (m/√rad)
    deriva_rumo_giro: tuple = (0.0035, 0.014)  # PD-18 (dono, 28/10): deriva de rumo no giro (rad/√rad)
    d435_pos: tuple = (0.0576235, 0.01753, 0.42987)  # lidar_sim/sensores/montagem.py: posição da D435i (m)
    d435_pitch: float = 0.8307767  # lidar_sim/sensores/montagem.py: pitch da D435i (rad)


@dataclass(frozen=True)
class Percepcao:  # I §2.4; PERC §2; PD-5..PD-10, PD-42
    ligada: bool = True  # S §4: PERCEPCAO_LIDAR
    celula: float = 0.10  # I §2.4: tamanho da célula do mapa (m)
    n_recorte: int = 21  # I §2.4: células do recorte por lado (21 × 21 = 2 × 2 m)
    n_interno: int = 51  # I §2.4: células do mapa interno por lado (5 × 5 m, centrado)
    altura_clip: float = 1.0  # I §2.4: altura cortada em ±1 m
    raio_min: float = 0.85  # PD-10: raio do corpo a excluir (m); braço + 5 cm
    raios_por_passo: int = 205  # PD-5: raios do lidar simplificado por passo
    alcance: tuple = (0.1, 6.0)  # PD-5: alcance do lidar (m)
    ruido_alcance: float = 0.02  # PERC §2: ruído de alcance (m)
    ruido_angulo_graus: float = 0.15  # PERC §2: ruído de ângulo (graus)
    perda: float = 0.01  # PERC §2: fração de raios perdidos
    ruido_incl_graus: float = 0.5  # PERC §2: ruído de inclinação do IMU (graus)
    sigma_ref: float = 0.05  # PD-6: σ de referência da confiança (m); I §2.4
    q_desloc: float = 4e-4  # PD-7: ruído de processo por deslocamento
    q_giro: float = 4e-4  # PD-7: ruído de processo por giro
    q_tempo: float = 2.5e-5  # PD-7: ruído de processo por tempo
    sigma_fixo: float = 0.02  # PD-42: piso de σ da medida (m)
    margem_corpo: float = 0.03  # PD-10: margem do filtro do corpo (m)
    mid360_pos: tuple = (0.0002835, 0.00003, 0.428434)  # PERC §2; montagem.py: posição do MID-360 (m)
    mid360_quat: tuple = (0.0, 0.99967, 0.0, -0.02556)  # PERC §2; montagem.py: quaternion do MID-360
    limiar_visto: float = 0.5  # D8: célula do recorte conta como vista com confiança acima disto


@dataclass(frozen=True)
class DR:  # S §12, DR §5; PD-24; §6.8 (quando: startup, reset, intervalo, portão, refino)
    atrito_pe: tuple = (0.3, 1.0)  # §6.8 startup: atrito do pé, compartilhado entre as geoms do pé
    massa_tronco: tuple = (-1.0, 3.0)  # §6.8 startup: massa somada ao torso_link (kg)
    vies_encoder: float = 0.015  # §6.8 startup: viés de encoder (rad)
    atraso_inicio: tuple = (0, 0)  # 11/11 (§2): sem atraso no início; §6.8 reset: atraso da ação, propriocepção e mapa (passos)
    atraso_portao: tuple = (0, 2)  # §6.8 PEGAR no portão do nível 0 (passos); PD-28. 11/11: o teto do atraso é ceil(atraso_portao[1] · restricao); antes ligava quando o PEGAR passava no nível 0
    atraso_refino: tuple = (0, 3)  # §6.8 refino: atraso 0–2 → 0–3 (passos); PD-25
    degrau_atraso_refino: int = 3  # §6.8; PD-41: o atraso global vai a atraso_refino quando o degrau global chega aqui
    # §6.5 (29/10: sai do observacoes.py): ruído do ator, ± antes da escala; a capacidade do atraso é atraso_refino[1]
    ruido_obs: tuple = (("giro_base", 0.2), ("gravidade", 0.05), ("juntas", 0.01), ("vel_juntas", 1.5))
    empurrao: float = 0.5  # §6.8 intervalo: empurrão em x e y (m/s, ±)
    # ⚠ o relógio de um termo de intervalo que é função não reinicia no reset do episódio (mjlab
    # managers/event_manager.py:226 só reinicia os termos que são classe): com intervalo fixo, ele não sai de fase
    periodo_empurrao_s: tuple = (3.0, 7.0)  # 17/11, T6: sorteado por env, média 5 s (a da Unitree); o fixo punha todos no mesmo passo
    vies_imu_giro: float = 0.05  # §6.8 ANDAR no portão: viés do giro da base (rad/s)
    vies_imu_incl_graus: float = 1.0  # §6.8 ANDAR no portão: inclinação fixa do IMU (graus)
    atrito_pad: tuple = (0.6, 1.0)  # §6.8 PEGAR no portão; PD-46: atrito dos pads de palma
    atrito_laje: tuple = (0.3, 1.0)  # §6.8 PEGAR no portão; PD-46: atrito da laje
    passo_mu_pad: float = 0.025  # §6.8: a borda de baixo do μ dos pads desce 0,025 por nível
    mu_pad_min: float = 0.5  # §6.8: piso do μ dos pads
    com_caixa: bool = False  # §6.8; PD-38: liga o dr.body_com_offset (nasce desligada)
    com_caixa_frac0: tuple = (0.2, 0.2)  # §6.8 PEGAR no portão: CoM da caixa (xy; z; × meia aresta)
    com_caixa_frac_max: tuple = (0.3, 0.2)  # §6.8 níveis seguintes: CoM da caixa (xy; z; × meia aresta)
    # §6.8 CARREGAR: impulso na caixa (N), por eixo: o apply_body_impulse sorteia por componente, ‖F‖ ≤ 19,9 N (P3)
    forca_caixa_N: tuple = (-11.5, 11.5)
    forca_caixa_dur_s: tuple = (0.1, 0.3)  # §6.8 CARREGAR: duração do impulso (s)
    forca_caixa_periodo_s: tuple = (3.0, 8.0)  # §6.8 CARREGAR: intervalo entre impulsos (s)
    rfi: tuple = (0.05, 0.1)  # §6.8: RFI × limite de torque (início; refino)
    pd: tuple = (0.9, 1.1)  # §6.8 refino: faixa do ganho do PD no degrau 5 (degrau 0 = 1,0)
    forca_motor: tuple = (0.9, 1.1)  # §6.8 refino: faixa da força do motor no degrau 5
    forca_motor_bracos: tuple = (0.8, 1.1)  # §6.8 refino: faixa da força do motor dos braços
    # §6.8 refino: solref[0] das geoms que mandam no contato: pés, pads, laje e caixa (P17)
    solref: tuple = (0.015, 0.03)
    solref_base: float = 0.02  # §6.8 refino: solref[0] no degrau 0; PD-41


@dataclass(frozen=True)
class Refino:  # S §11.5; §6.9
    # 30/10 (P1): saíram `regras`, `fator_por_degrau` e `tarefas_fator` (sem leitor no pacote). Os pares das regras
    # moram nas suas seções (`Recompensa.laje_joelho_N`, `sigma_pouso`; `Alvos.incl_*`; `Terminacao.chegada`).
    degrau_batente: int = 1  # §6.9: batente e hip_yaw > 1 rad ligados a partir deste degrau


@dataclass(frozen=True)
class Knobs:  # agregador; g1_limpo/knobs.py:1608-1628
    contrato: Contrato = Contrato()
    cena: Cena = Cena()
    comando: Comando = Comando()
    cadeia: Cadeia = Cadeia()
    detector: Detector = Detector()
    alvos: Alvos = Alvos()
    recompensa: Recompensa = Recompensa()
    terminacao: Terminacao = Terminacao()
    balanceador: Balanceador = Balanceador()
    niveis: Niveis = Niveis()
    terreno: Terreno = Terreno()
    estimador: Estimador = Estimador()
    percepcao: Percepcao = Percepcao()
    dr: DR = DR()
    refino: Refino = Refino()


ATIVO = Knobs()
# 30/10 (P20): o torque máximo por junta, na ordem de JUNTAS, montado da tabela por regex (`Recompensa.tau_max`) no
# import. Uma junta casa uma regex só (test_knobs). A cerca do torque e o evento `rfi` vão importá-lo daqui (H2, H4).
TAU_MAX = tuple(next(v for rx, v in ATIVO.recompensa.tau_max if re.fullmatch(rx, j)) for j in JUNTAS)


def dim_ator(c: Contrato = Contrato()) -> int:  # I §2.1: 1 457 números por passo (16/11, T4: com o `fase`)
    # canais × histórico; o bloco sem histórico (mapa, 0) entra uma vez
    return sum(canais * max(hist, 1) for _nome, canais, _escala, hist in c.blocos_ator)


def caminho(rel: str) -> Path:  # relativo à raiz do repo: g1_v3/knobs.py → parents[1]
    return Path(__file__).resolve().parents[1] / rel


def q_de_pe(c: Contrato = Contrato()) -> np.ndarray:  # I §2.2: (29,); A3 gera referencias.npz
    with np.load(caminho(c.referencias)) as npz:
        return np.array(npz["q_de_pe"])


def escala_por_junta(c: Contrato = Contrato()) -> tuple:  # I §3; 11/11: (29,) rad por unidade, na ordem de JUNTAS
    # o punho (wrist_pitch e wrist_yaw) usa a escala do mjlab; com 0,25 e kp 40 ele pedia 10 N·m com limite de 5
    return tuple(c.escala_acao_punho if re.fullmatch(r".*_wrist_(pitch|yaw)_joint", j) else c.escala_acao
                 for j in JUNTAS)
