"""Observações do ator e do crítico da v3 (D2 do plano; §6.3, §6.4, §6.5, §6.6; S §19.1; PD-25, PD-28).

⚠ CONTRATO DO LAYOUT (herdado do `g1_limpo/observacoes.py`): a ordem dos termos é o contrato. Um termo novo
entra SEMPRE por último, e nos dois grupos na mesma ordem. Exceção do crítico: `tarefa_critico` fica por último
(o `PPOPorTarefa` lê as 6 últimas colunas), e o termo novo entra antes dele. Inserir no meio desloca o peso da
primeira camada em silêncio. O teste `test_ordem_dos_termos_do_ator_e_do_critico` trava a ordem da §6.5.
Exceção de 16/11 (T4): o `fase` entra logo depois do `comando`, no ator e no crítico; o layout muda e a corrida é do zero.

⚠ O mjlab cria o `DelayBuffer` com a capacidade do cfg (`observation_manager.py:465-475`): por isso os cinco
termos com atraso nascem com `delay_max_lag` 3, e o evento `atraso` (D7) define o teto inicial como `atraso_inicio[1]`, que vale 0 desde 11/11, no startup.

Os termos `n_*` não existem aqui: as observações não têm núcleo de recompensa. Os núcleos puros são
`passo_de_percepcao` (o mapa, sobre tensores) e `referencia_do_alvo`; os demais termos são funções finas
que leem o env. A guarda `atualiza_percepcao` roda o mapa e a caixa estimada uma vez por passo para o env inteiro (o ator
e o crítico têm cada um um termo `mapa` e um `caixa`, e sem a guarda o filtro e o estimador andariam o dobro).

Ruído e capacidade do atraso vêm do `knobs` (`DR.ruido_obs`, `DR.atraso_refino`, §6.5); os divisores de
normalização do crítico (degrau, massa) ficam como constantes deste módulo, porque o `knobs` não tem campo para eles.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from mjlab.envs import mdp as mdp_env
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.utils.lab_api.math import (axis_angle_from_quat, matrix_from_quat, quat_apply_inverse,
                                      quat_conjugate, quat_mul)
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from g1_v3 import alvos, knobs
from g1_v3.balanceador import TAREFAS as CADEIA, no_degrau
from g1_v3.estimador import alvo_no_frame_da_base, visivel, yaw
from g1_v3.percepcao_lidar import filtra_corpo, pontos_no_frame_do_mapa

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

    from g1_v3.knobs import Knobs, Percepcao

K = knobs.ATIVO
ANDAR, CARREGAR, BOTAR = (knobs.TAREFAS.index(n) for n in ("ANDAR", "CARREGAR", "BOTAR"))
N_TAREFAS = len(knobs.TAREFAS)  # 6 canais one-hot (§6.5 `tarefa`)
# 13/11, M7: P0–B3 (6), pega fechada, bota fechada, perda e "nenhum" (§6.5 `alvo_macro`; 03/12, T28: o B2 saiu, 10 canais)
N_ALVO_MACRO = len(knobs.ALVOS) + 4
_CAMERA = "d435"  # site da D435i no torso (cena.py); o eixo x é o óptico (PD-11)
# Os 9 pontos da caixa (PD-11), em fração da meia aresta: o centro (o primeiro, que o `visivel` exige) e os 8 cantos.
_CANTOS = torch.tensor([[0.0, 0.0, 0.0]] + [[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)
                                            for sz in (-1.0, 1.0)])

# ⚠ Ruído do ator, ±, aplicado ANTES da escala (pipeline do mjlab: compute → noise → clip → scale → delay →
# history). Os valores são `DR.ruido_obs` (§6.5).
# Atraso 0–1 passo sorteado por episódio nos cinco termos de §6.5 (PD-25). A capacidade é `DR.atraso_refino[1]` (PD-28).
_ATRASO = ("giro_base", "gravidade", "juntas", "vel_juntas", "mapa")
# ⚠ `knobs.NUNCA` (10⁹ passos): o sorteio do lag acontece no 1º passo depois do reset e fica
# (`delay_buffer.py:247-258`).

# Divisores do crítico (§6.5): degrau /5, massa /5 kg. Não há campo no `knobs` para eles.
_ESC_DEGRAU = 5.0
_ESC_MASSA_KG = 5.0
_ESC_FORCA_N = 100.0  # força do crítico em N (§6.5, normalização de contrato; P7)

# Sites dos pés (g1.xml do mjlab, linha 100): a sola sai do z do site menos `site_pe_de_pe` (D2).
_PES_SITIOS = ("left_foot", "right_foot")
with np.load(knobs.caminho("g1_v3/dados/capsulas.npz")) as _caps:  # PD-10: 33 cápsulas do MJCF
    _CORPO = [str(s) for s in _caps["corpo"]]
    _P0 = torch.as_tensor(_caps["p0"], dtype=torch.float32)
    _P1 = torch.as_tensor(_caps["p1"], dtype=torch.float32)
    _RAIO = torch.as_tensor(_caps["raio"], dtype=torch.float32)
    _BRACO = torch.as_tensor(_caps["braco"], dtype=torch.bool)  # as 8 cápsulas dos braços (PD-11: oclusão)
_CORPO_UNICOS = list(dict.fromkeys(_CORPO))  # `find_bodies` não aceita nome repetido com preserve_order
_IDX_CORPO = torch.tensor([_CORPO_UNICOS.index(n) for n in _CORPO], dtype=torch.long)


def _magnitude(k: knobs.Estimador, g: int, degraus: int) -> dict:
    """Magnitudes do `EstimadorCaixa.passo` no degrau global `g` de `degraus` (§6.3 "Fase H"; H5b; P7, P21).

    Cada par (início, refino) de `knobs.Estimador` vai por `no_degrau`: g = 0 dá o início, g = `degraus` dá o refino.
    ⚠ A posição é em metros no início e em fração da distância no refino: `sigma_pos` e `sigma_pos_rel` são o mesmo
    par, cada um com o zero do outro lado.
    """
    (med_i, p90_i), (med_r, p90_r) = k.ori_graus  # ((mediana, p90) do início; (mediana, p90) do refino)
    return {"sigma_pos": no_degrau(k.sigma_pos[0], 0.0, g, degraus),
            "sigma_pos_rel": no_degrau(0.0, k.sigma_pos[1], g, degraus),
            "ori_mediana_graus": no_degrau(med_i, med_r, g, degraus),
            "ori_p90_graus": no_degrau(p90_i, p90_r, g, degraus),
            "ori_leitura_graus": no_degrau(*k.ori_leitura_graus, g, degraus),
            "perda": no_degrau(*k.perda, g, degraus), "vies_meia": no_degrau(*k.vies_meia, g, degraus),
            "vies_pos": no_degrau(*k.vies_pos, g, degraus), "rajada_taxa": no_degrau(*k.rajada_taxa, g, degraus)}

# Índices de ALVOS: P0–P2 e B1 usam a pose de IK da pelve e do tronco; P3 usa a pose com caixa; B3, de pé.
_IK = [knobs.ALVOS.index(n) for n in ("P0", "P1", "P2", "B1")]
_P3 = knobs.ALVOS.index("P3")
_B3 = knobs.ALVOS.index("B3")


# --- núcleos puros (sobre tensores; o teste chama estes) -----------------------------------------------------

def passo_de_percepcao(filtro, dist, dirs_s, sensor_pos_w, sensor_rot_w, base_pos_w, rumo, z_pe_min_w,
                       incl_imu, capsulas_w, raios, dxy_b, dpsi, z_ref, dt, k: Percepcao, gerador
                       ) -> torch.Tensor:
    """Uma leitura do lidar → mapa de 882 canais (I §2.4, PERC §0). Ordem: pontos → corpo → transporte → Kalman.

    ⚠ `prediz` tem de vir ANTES de `atualiza`: o transporte move o mapa que a leitura nova vai preencher.
    ⚠ `gerador` None desliga o ruído e a perda (teste determinístico, §6.3).
    """
    pontos, pontos_w, validos = pontos_no_frame_do_mapa(dist, dirs_s, sensor_pos_w, sensor_rot_w, base_pos_w,
                                                        rumo, z_pe_min_w, incl_imu, k, gerador)
    validos = filtra_corpo(pontos_w, validos, capsulas_w, raios, sensor_pos_w, k.raio_min, k.margem_corpo)
    filtro.prediz(dxy_b, dpsi, z_ref, dt)
    filtro.atualiza(pontos, validos, dist)
    return filtro.recorte()


def referencia_do_alvo(indice, h, a, ref: alvos.Referencias, k: knobs.Alvos, s) -> torch.Tensor:
    """Canais da referência do alvo corrente (E,8): palmas (6), pelve (1) e tronco (1). §6.6. `s` (E,) em [0, 1] é o apoio da
    caixa na laje, que afasta as palmas no B1 (`alvos.palmas_alvo_caixa`).

    ⚠ Zero (nunca NaN) com alvo −1: `torch.where` com ramo zero, e não multiplicação (NaN × 0 = NaN).
    ⚠ `torch.where` avalia os dois ramos; por isso `ref.pelve_z` roda para todo env mesmo fora de P0–P2 e B1.
    """
    palmas = alvos.palmas_alvo_caixa(indice, a, k, s).reshape(-1, 6)
    ik = torch.isin(indice, torch.tensor(_IK, device=indice.device))
    p3 = indice == _P3
    b3 = indice == _B3
    z = torch.zeros(h.shape[0], dtype=h.dtype, device=h.device)
    pelve = torch.where(ik, ref.pelve_z(h, a),
                        torch.where(p3, ref.pelve_com_caixa(a), torch.where(b3, z + ref.pelve_de_pe, z)))
    tronco = torch.where(ik, ref.tronco(h, a), z)
    return torch.cat([palmas, pelve[:, None], tronco[:, None]], -1).to(palmas.dtype)


# --- invólucros (leem o env; o crítico e o ator usam os mesmos) ------------------------------------------------

def um_de_seis(env: ManagerBasedRlEnv) -> torch.Tensor:
    """One-hot de `v3_tarefa` em TAREFAS (6 canais, §6.5 `tarefa`). ⚠ Sem ruído: ruído faria estados mistos."""
    return torch.nn.functional.one_hot(env.v3_tarefa, num_classes=N_TAREFAS).float()


def atualiza_percepcao(env: ManagerBasedRlEnv) -> None:
    """Guarda: o mapa (com o lidar ligado) e a caixa estimada rodam uma vez por `common_step_counter` (§6.3, §6.4).

    No mesmo passo, só voltam: o estimador dá um passo só por passo da política, mesmo com dois grupos lendo.
    """
    if env.v3_percepcao_passo == env.common_step_counter:
        return
    # a cena sai do `k` do make_env_cfg: sem o lidar nela não há leitura, mesmo que o ATIVO do módulo diga ligada
    if "lidar" in env.scene.sensors:
        env.v3_mapa_obs = _calcula_percepcao(env)
    env.v3_caixa_obs = _calcula_caixa(env)
    env.v3_percepcao_passo = env.common_step_counter


def mapa(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Termo `mapa` do ator e do crítico: a guarda e o buffer. Histórico 0 e atraso 0–1 (§6.5)."""
    atualiza_percepcao(env)
    return env.v3_mapa_obs


def caixa(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Termo `caixa` do ator e do crítico (E8): `v3_caixa_obs` (E,11), a caixa estimada e o alvo (§6.5)."""
    atualiza_percepcao(env)
    return env.v3_caixa_obs


def _pontos_da_caixa(pos, quat, meia) -> torch.Tensor:
    """Os 9 pontos da caixa no mundo (E,9,3): o centro e os 8 cantos, a `meia` aresta de cada env (PD-11)."""
    R = matrix_from_quat(quat)
    return pos[:, None] + torch.einsum("eij,epj->epi", R, _CANTOS.to(pos)[None] * meia[:, None, None])


def _calcula_caixa(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Caixa estimada (E,11): `saida_b` (8) e o alvo corrente no frame da base (3), pelo `v3_estimador` (I §2.3).

    A leitura usa a visibilidade da D435i (o site `d435`, o FOV do RGB, os 9 pontos e as cápsulas dos braços; PD-11)
    e a distância câmera-caixa para o σ relativo.
    ⚠ Zero no ANDAR, esperas incluídas, e zero no alvo do CARREGAR (E8). Fora do BOTAR, zero sem alvo (`v3_alvo_idx`
    < 0: o `v3_alvo_w` pode ser velho). No BOTAR o alvo zera com o latch do aviso (`v3_aviso`), como o driver (F9 R5):
    o índice cai no fecho do B3, antes do aviso.
    """
    robo, caixa_ = env.scene["robot"], env.scene["box"]
    ids, _ = robo.find_sites((_CAMERA,))
    cam_pos, cam_rot = robo.data.site_pos_w[:, ids][:, 0], robo.data.site_quat_w[:, ids][:, 0]
    pos, quat = caixa_.data.root_link_pos_w, caixa_.data.root_link_quat_w
    capsulas, raios = _capsulas_w(robo)
    braco = _BRACO.to(raios.device)
    vis = visivel(cam_pos, cam_rot, _pontos_da_caixa(pos, quat, env.v3_meia), capsulas[:, braco], raios[braco],
                  K.estimador)
    mag = _magnitude(K.estimador, env.v3_cur.degrau_global(), K.balanceador.degraus)
    ids_palmas, _ = robo.find_sites(("left_palm", "right_palm"))
    env.v3_estimador.passo(env.common_step_counter * env.step_dt, pos, quat, env.v3_meia, vis, mag,
                           (pos - cam_pos).norm(dim=-1), palmas_w=robo.data.site_pos_w[:, ids_palmas])
    odo, tarefa = env.v3_odo, env.v3_tarefa
    saida = env.v3_estimador.saida_b(odo, robo.data.root_link_quat_w)
    alvo = alvo_no_frame_da_base(env.v3_alvo_w, odo)
    zera = (tarefa == CARREGAR) | torch.where(tarefa == BOTAR, env.v3_aviso, env.v3_alvo_idx < 0)
    alvo = torch.where(zera[:, None], torch.zeros_like(alvo), alvo)
    out = torch.cat([saida, alvo], -1)
    return torch.where((tarefa == ANDAR)[:, None], torch.zeros_like(out), out)


def giro_base(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Giro da base (E,3): o sensor do mjlab mais o viés fixo do episódio, `v3_vies_giro` (evento `vies_imu`)."""
    return mdp_env.builtin_sensor(env, sensor_name="robot/imu_ang_vel") + env.v3_vies_giro


def gravidade(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Gravidade projetada no frame do IMU (E,3): a do mjlab girada pela inclinação fixa `v3_incl_imu` (DR §3.4)."""
    return torch.einsum("eij,ej->ei", env.v3_incl_imu, mdp_env.projected_gravity(env))


def _calcula_percepcao(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Lê o env e chama `passo_de_percepcao`. Também gira o padrão do MID-360 para o próximo passo (PERC §5).

    ⚠ O padrão lido agora é `direcoes(passo)`, e o copiado para o sensor é `direcoes(passo + 1)`: o raio
    do passo seguinte já sai na direção certa. ⚠ `z_ref` usa o pé mais baixo do frame da odometria (PD-7):
    a altura estimada da base mais a altura relativa do pé, medida no sim.
    """
    robo = env.scene["robot"]
    lidar = env.scene.sensors["lidar"]
    passo = env.common_step_counter
    dirs_s = env.v3_padrao.direcoes(passo)
    lidar._local_directions.copy_(env.v3_padrao.direcoes(passo + 1))
    base_pos, base_quat = robo.data.root_link_pos_w, robo.data.root_link_quat_w
    z_pe = z_pe_min(robo, env.v3_ref)
    capsulas_w, raios = _capsulas_w(robo)
    dxy_b, dpsi, _dz = env.v3_odo.delta_b()
    z_ref = env.v3_odo.pos_w[:, 2] + (z_pe - base_pos[:, 2])
    # O ruído do lidar sai do `v3_gerador` (§6.4); o teste determinístico chama `passo_de_percepcao` com None.
    return passo_de_percepcao(env.v3_filtro, lidar.data.distances, dirs_s, lidar.data.pos_w,
                              matrix_from_quat(lidar.data.quat_w), base_pos, yaw(base_quat), z_pe,
                              env.v3_incl_imu, capsulas_w, raios, dxy_b, dpsi, z_ref, env.step_dt,
                              K.percepcao, env.v3_gerador)


def z_pe_min(robo, ref: alvos.Referencias) -> torch.Tensor:
    """Altura (E,) da sola mais baixa: o menor z dos sites dos pés, menos `site_pe_de_pe` (D2).

    ⚠ `site_pe_de_pe` é a altura do site `left_foot` sobre a sola, medida no `gera_referencias.py` com o mesmo
    site: o z do site menos ele dá a sola, para os dois pés.
    """
    ids, _ = robo.find_sites(_PES_SITIOS)
    return robo.data.site_pos_w[:, ids, 2].amin(dim=1) - ref.site_pe_de_pe


def _capsulas_w(robo) -> tuple[torch.Tensor, torch.Tensor]:
    """Cápsulas do corpo no mundo: (E,33,2,3) com os extremos p0, p1, e os raios (33,). PD-10.

    ⚠ `capsulas.npz` repete o nome do corpo (33 cápsulas, menos corpos): a pose sai por índice, e não por
    `find_bodies` direto, que devolveria um corpo só uma vez.
    """
    ids, _ = robo.find_bodies(_CORPO_UNICOS, preserve_order=True)
    idx = _IDX_CORPO.to(robo.data.body_link_pos_w.device)
    pos = robo.data.body_link_pos_w[:, ids][:, idx]  # (E,33,3)
    rot = matrix_from_quat(robo.data.body_link_quat_w[:, ids][:, idx])  # (E,33,3,3)
    p0 = pos + torch.einsum("eaij,aj->eai", rot, _P0.to(pos))
    p1 = pos + torch.einsum("eaij,aj->eai", rot, _P1.to(pos))
    return torch.stack([p0, p1], dim=2), _RAIO.to(pos)


def _no_frame_da_base(env: ManagerBasedRlEnv, p_w: torch.Tensor) -> torch.Tensor:
    """Vetor de mundo (E,3) no frame da base: `R(q_base)⁻¹ · (p − p_base)`. ⚠ Só para pontos, não velocidades."""
    robo = env.scene["robot"]
    return quat_apply_inverse(robo.data.root_link_quat_w, p_w - robo.data.root_link_pos_w)


def caixa_verdade(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Caixa real (E,7): posição (3), rotvec (3) e meia aresta (1), no frame da base. Zero no ANDAR. §6.5."""
    robo, caixa = env.scene["robot"], env.scene["box"]
    rel = quat_mul(quat_conjugate(robo.data.root_link_quat_w), caixa.data.root_link_quat_w)
    val = torch.cat([_no_frame_da_base(env, caixa.data.root_link_pos_w), axis_angle_from_quat(rel),
                     env.v3_meia[:, None]], -1)
    return torch.where((env.v3_tarefa == ANDAR)[:, None], torch.zeros_like(val), val)


def alvo_verdade(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Alvo corrente (E,3) no frame da base; zero com alvo −1 (§6.6). `v3_alvo_w` é do comando (§6.4)."""
    val = _no_frame_da_base(env, env.v3_alvo_w)
    return torch.where((env.v3_alvo_idx >= 0)[:, None], val, torch.zeros_like(val))


def alvo_macro(env: ManagerBasedRlEnv) -> torch.Tensor:
    """One-hot (E,10) do estado da cadeia (13/11, M7; 03/12, T28): 0–5 o índice de ALVOS (P0–B3), 6 pega fechada, 7 bota
    fechada, 8 perda, 9 nenhum. Prioridade: perda, bota fechada, pega fechada (com o índice no P3), índice < 0, índice.

    ⚠ O crítico precisa ver o que a renda lê: a pega fechada paga 24/s e a aberta 18·h + 3Φ·c·q; o ANDAR final (bota fechada)
    paga 36/s e o ANDAR depois da perda 0, e os três tinham o mesmo "nenhum". O `PPOPorTarefa._grupo` lê esta fatia.
    """
    na = len(knobs.ALVOS)
    idx = env.v3_alvo_idx
    slot = torch.where(idx < 0, torch.full_like(idx, na + 3), idx)
    slot = torch.where((idx == _P3) & env.v3_pega_fechada, torch.full_like(idx, na), slot)
    slot = torch.where(env.v3_bota_fechada, torch.full_like(idx, na + 1), slot)
    slot = torch.where(env.v3_perdeu, torch.full_like(idx, na + 2), slot)
    return torch.nn.functional.one_hot(slot, num_classes=N_ALVO_MACRO).float()


def privilegiados(env: ManagerBasedRlEnv, fase: bool = False) -> torch.Tensor:
    """Termo `fase` do ator e do crítico (E,2) ou `privilegiados` só do crítico (E,4; 13/11, M7; 16/11, T4).

    `fase=True`: seno e cosseno da fase do relógio de marcha (`v3_fase_marcha`). O ator o vê, como o `feet_gait` da
    Unitree, porque o `passo` paga a fase e o ator não podia saber qual pé apoiar; o robô real a calcula pelo tempo com
    comando acima de `limiar_marcha` (19/11, T12: com comando zero ela para; a regra dos drivers em `pilota_v3.main`).
    `fase=False`: relógio ligado, o fator h da renda da etapa (M5), a lacuna até o melhor Φ da etapa e o z da etapa
    corrente (20/11, T13: a escala da zona do fecho, 0 fora de etapa).

    ⚠ O canal 3 era o log1p(σ) do Φ do alvo (C4); a T13 o troca pelo z, que já está em [0, 1]. A dimensão não muda, e o
    crítico de um checkpoint antigo passa por um transiente.

    ⚠ Lacuna = relu(melhor Φ − Φ): o Φ é −1 sem alvo (sentinela), e o `clamp` o trata como 0. Sem ruído (§6.5).
    """
    if fase:
        ang = 2 * torch.pi * env.v3_fase_marcha
        return torch.stack([ang.sin(), ang.cos()], dim=-1)
    lacuna = torch.relu(env.v3_phi_melhor - env.v3_phi.clamp(min=0.0))
    # o 0 no fim do vetor é o z do índice −1 (sem etapa)
    z = torch.tensor([*env.v3_cur.z, 0.0], device=env.v3_alvo_idx.device)[env.v3_alvo_idx]
    return torch.stack([env.v3_marcha_on.float(), env.v3_h, lacuna, z], dim=-1)


def referencia(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Canais (E,8) da referência do alvo: a do Φ, `recompensas.ref_do_alvo` (§6.6; F9 S4). O topo é por alvo."""
    from g1_v3 import recompensas  # import dentro da função: evita o ciclo com `recompensas`
    return recompensas.ref_do_alvo(env, env.v3_alvo_idx)


def niveis(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Nível/máximo de cada tarefa da cadeia (E,4). O balanceador é global, então o valor é o mesmo em todo env.

    Divisor (§6.5, "nível/n"): o máximo vem do próprio `Curriculo.max_nivel`, sem refazer a tabela.
    """
    cur = env.v3_cur
    val = torch.tensor([[cur.nivel(t) / cur.max_nivel[t] for t in CADEIA]], dtype=torch.float32,
                       device=env.device)
    return val.expand(env.num_envs, -1).clone()


def degrau(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Degrau do refino da tarefa corrente, em (E,1), dividido por 5 (§6.5)."""
    return env.v3_degrau.float()[:, None] / _ESC_DEGRAU


def massa(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Massa da caixa (E,1), em kg dividida por 5 (§6.5). `v3_massa` é escrito pelo `eventos`."""
    return env.v3_massa[:, None] / _ESC_MASSA_KG


def forca_caixa(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Força total robô → caixa (E,1), em N dividida por 100 (§6.5; P7).

    É a soma dos MÓDULOS das fatias do `caixa_robo` (`metricas.forca_robo_caixa`, S §6.2): o `aperto` do crítico
    depende da força por face, e a força total é o que o crítico precisa ver.
    ⚠ Import dentro da função: o `metricas` importa o `recompensas`, e o `comando` importa este módulo.
    """
    from g1_v3 import metricas  # import dentro da função: evita o ciclo com `metricas`
    return metricas.forca_robo_caixa(env)[:, None] / _ESC_FORCA_N


# --- grupos ----------------------------------------------------------------------------------------------------

def grupos(k: Knobs) -> dict[str, ObservationGroupCfg]:
    """Os grupos `actor` (com corrupção) e `critic` (sem corrupção), com os termos de §6.5 na ordem.

    Escala e histórico vêm do `Contrato.blocos_ator` (I §2.1); ruído e capacidade do atraso, de `DR` (§6.5).
    Com `Percepcao.ligada` False, o `mapa` sai dos dois grupos e os outros ficam na mesma ordem.
    O crítico usa os mesmos termos do ator (o `fase` incluído), sem ruído e sem atraso, e depois os canais privilegiados.
    """
    escala = {n: e for n, _c, e, _h in k.contrato.blocos_ator}
    historico = {n: h for n, _c, _e, h in k.contrato.blocos_ator}
    ruido_de = dict(k.dr.ruido_obs)
    cap_atraso = k.dr.atraso_refino[1]

    def termo(nome, func, params=None, ator=False, hist_padrao=0):
        # ator: ruído e atraso, nos termos das listas. Crítico: nem um nem outro (§6.5).
        ruido = ruido_de.get(nome) if ator else None
        atraso = ator and nome in _ATRASO
        cfg = ObservationTermCfg(
            func=func, params=params or {}, scale=escala.get(nome, 1.0),
            history_length=historico.get(nome, hist_padrao),
            noise=Unoise(n_min=-ruido, n_max=ruido) if ruido else None,
        )
        if atraso:
            cfg.delay_min_lag = 0
            cfg.delay_max_lag = cap_atraso
            cfg.delay_update_period = knobs.NUNCA
            cfg.delay_per_env_phase = False
        return cfg

    nove = [  # (nome, função, params do ator); o crítico tira o viés do juntas (joint_pos sem `biased`)
        ("giro_base", giro_base, {}),
        ("gravidade", gravidade, {}),
        ("comando", mdp_env.generated_commands, {"command_name": "twist"}),
        ("fase", privilegiados, {"fase": True}),  # 16/11, T4: a fase do relógio vai ao ator; sem ruído nem atraso
        ("juntas", mdp_env.joint_pos_rel, {"biased": True}),
        ("vel_juntas", mdp_env.joint_vel_rel, {}),
        ("acao", mdp_env.last_action, {}),
        ("tarefa", um_de_seis, {}),
        ("caixa", caixa, {}),
        ("mapa", mapa, {}),
    ]
    if not k.percepcao.ligada:  # sem o lidar, o `mapa` não entra no ator nem no crítico (§6.5)
        nove = [t for t in nove if t[0] != "mapa"]
    ator = {n: termo(n, f, p, ator=True) for n, f, p in nove}
    critico = {n: termo(n, f, {} if n == "juntas" else p) for n, f, p in nove}
    critico.update({  # sem histórico, salvo `vel_lin_base` (histórico 5, §6.5)
        "vel_lin_base": termo("vel_lin_base", mdp_env.builtin_sensor, {"sensor_name": "robot/imu_lin_vel"},
                              hist_padrao=5),
        "caixa_verdade": termo("caixa_verdade", caixa_verdade),
        "alvo_verdade": termo("alvo_verdade", alvo_verdade),
        "alvo_macro": termo("alvo_macro", alvo_macro),
        "referencia": termo("referencia", referencia),
        "niveis": termo("niveis", niveis),
        "degrau": termo("degrau", degrau),
        "massa": termo("massa", massa),
        "forca_caixa": termo("forca_caixa", forca_caixa),
        "privilegiados": termo("privilegiados", privilegiados),  # 13/11, M7; antes do one-hot, que fica por último
        "tarefa_critico": termo("tarefa_critico", um_de_seis),
    })
    return {
        "actor": ObservationGroupCfg(terms=ator, concatenate_terms=True, enable_corruption=True),
        "critic": ObservationGroupCfg(terms=critico, concatenate_terms=True, enable_corruption=False),
    }
