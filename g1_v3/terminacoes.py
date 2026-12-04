"""Terminações da v3 da fase D: o fim da cadeia (`time_out`) e a queda (plano §6.5, D6; PD-21).

Cada termo é um núcleo puro sobre tensores (`n_*`) mais um invólucro fino que lê o env. O teste
chama o núcleo com tensores sintéticos. `fim_da_cadeia`, `queda` (D), `caixa_perdida` (E), `chegada` (F) e
`batente` (H, sobre `potencial.curso`).

⚠ TERMINAR SÓ O QUE NÃO TEM COMO SER PAGO (princípio do g1_limpo/terminacoes.py). A queda é o
caso que o robô não recupera. Nas tarefas de andar, a inclinação de marcha (0,8 rad) e a pelve
a menos de 0,20 m do terreno; na manipulação, só 70° ou o joelho a menos de 0,05 m. Inclinar
para pegar não é queda.

⚠ Toda altura é medida contra o TERRENO, e não contra a origem do mundo (PD-21). A origem do
subterreno pode estar a +1,4 m (escada, caixas). Medir contra o mundo daria "caiu" em cima do
degrau e "de pé" no buraco.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from g1_v3 import potencial
from g1_v3.knobs import ATIVO, FATIAS, JUNTAS, TAREFAS, Terminacao

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

# índices em TAREFAS (one-hot da I §2.2): o núcleo recebe o índice long, não o nome
_MARCHA = (TAREFAS.index("ANDAR"), TAREFAS.index("CARREGAR"))  # S §10: inclinação e pelve
_MANIP = (TAREFAS.index("PEGAR"), TAREFAS.index("BOTAR"))  # S §10: inclinação de 70° e joelho
_YAW_E, _YAW_D = JUNTAS.index("left_hip_yaw_joint"), JUNTAS.index("right_hip_yaw_joint")  # H3, como recompensas


def n_queda(tarefa, incl_rad, z_pelve_w, z_chao_pelve, z_joelho_w, z_chao_joelho,
            k: Terminacao) -> torch.Tensor:
    """(E,) bool. Cai se a inclinação passa do limite da tarefa ou a altura cai abaixo do mínimo.

    ANDAR e CARREGAR: incl > `incl_marcha` ou (z_pelve − z_chao_pelve) < `base_min`.
    PEGAR e BOTAR: incl > `incl_manip_graus` ou (z_joelho − z_chao_joelho) < `joelho_min`.
    Os dois z de chão vêm do terreno (`altura_pelve`, `altura_joelhos`), não do mundo (PD-21).
    `z_joelho_w` e `z_chao_joelho` são do joelho MAIS BAIXO: o invólucro escolhe o joelho.
    ⚠ O limite de manipulação está em graus e a inclinação em rad: converte-se aqui, uma vez.
    REORIENTAR e LEVANTAR não estão no env: caem em nenhum ramo e dão False.
    """
    marcha = (incl_rad > k.incl_marcha) | (z_pelve_w - z_chao_pelve < k.base_min)
    manip = (incl_rad > math.radians(k.incl_manip_graus)) | (z_joelho_w - z_chao_joelho < k.joelho_min)
    na_marcha = torch.isin(tarefa, torch.tensor(_MARCHA, device=tarefa.device))
    na_manip = torch.isin(tarefa, torch.tensor(_MANIP, device=tarefa.device))
    return (na_marcha & marcha) | (na_manip & manip)


def n_fim_da_cadeia(passos, passos_max, fim) -> torch.Tensor:
    """(E,) bool. Acaba no tempo máximo do episódio (S §7) ou quando a cadeia acabou (`v3_fim`)."""
    return (passos >= passos_max) | fim


def fim_da_cadeia(env: ManagerBasedRlEnv) -> torch.Tensor:
    """`time_out=True` no env_cfg (§6.5). Não se mascara por tarefa: a cadeia inteira acaba aqui.

    27/11, T19 §13.3: o episódio de terreno do ANDAR também acaba na travessia, sem penalidade (`time_out`). O mjlab tem o
    `terrain_edge_reached` (`velocity/mdp/terminations.py:71`), um retângulo a 95 % da meia célula (3,8 m); o daqui é um círculo
    de `dist_travessia` (3,5 m) em torno da origem da célula, no plano xy. ⚠ `episode_length_buf > 2`: no reset a posição lida
    ainda é a velha (a guarda do mjlab).
    ⚠ T19 §13.8: lê o `twist.pose_ult` (gravado no `compute` do passo anterior, no frame do mundo), e não `root_link_pos_w`. O registro
    do `sorteia_fatia` lê o mesmo buffer; com a leitura direta, no passo do término o `pose_ult` ainda estaria a ≤ `dist_travessia` e a
    travessia não contaria. O término sai um passo depois.
    """
    d = (env.command_manager.get_term("twist").pose_ult[:, :2] - env.scene.env_origins[:, :2]).norm(dim=-1)
    atravessou = ((env.v3_fatia == FATIAS.index("ANDAR")) & (env.scene["terrain"].terrain_types != 0)
                  & (d > ATIVO.terreno.dist_travessia) & (env.episode_length_buf > 2))
    return n_fim_da_cadeia(env.episode_length_buf, env.max_episode_length, env.v3_fim) | atravessou


def n_caixa_perdida(perdeu_agora, vira_andar: bool) -> torch.Tensor:
    """(E,) bool. A caixa caiu neste passo e a chave `caixa_perdida_vira_andar` está desligada (PD-27).

    Ligada, a perda vira ANDAR (`v3_tarefa`, no `comando.cadeia`) e o episódio segue: nunca termina aqui.
    ⚠ `perdeu_agora` é escrito pela cadeia no `compute`, que roda depois das terminações: o termo acaba no
    passo seguinte ao da detecção (0,02 s depois). No ramo `caiu` da perda a cobrança sai dois passos depois
    da física, porque `altura_caixa` só atualiza no `sense`.
    """
    return perdeu_agora & (not vira_andar)


def queda(env: ManagerBasedRlEnv, tarefas: tuple[str, ...]) -> torch.Tensor:
    """Invólucro de `n_queda`. Lê o robô e os sensores de altura da `cena.sensores` (PD-21).

    Altura do chão = z do frame − altura medida pelo sensor: o `TerrainHeightSensor` devolve a
    folga acima do terreno, e o z de chão sai da mesma conta que o núcleo faz.
    ⚠ `curriculo.mascara` é importado aqui dentro: o `curriculo.py` é de outra lane (D4) e o
    teste deste módulo não pode depender dele para importar.
    """
    from g1_v3.curriculo import mascara

    robo = env.scene["robot"]
    incl = torch.acos((-robo.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))

    sp = env.scene["altura_pelve"].data
    z_pelve = sp.frame_pos_w[:, 0, 2]
    z_chao_pelve = z_pelve - sp.heights[:, 0]

    sj = env.scene["altura_joelhos"].data
    z_j = sj.frame_pos_w[:, :, 2]  # (E,2): joelhos esquerdo e direito
    i = sj.heights.argmin(dim=-1, keepdim=True)  # o joelho mais baixo do terreno
    z_joelho = z_j.gather(-1, i).squeeze(-1)
    z_chao_joelho = (z_j - sj.heights).gather(-1, i).squeeze(-1)

    # 04/12, T31: na soltura (ANDAR publicado, trecho do BOTAR) a queda segue o BOTAR até o fecho do B3. `TODAS` já cobre o ANDAR.
    tarefa = torch.where(env.v3_soltura, _MANIP[1], env.v3_tarefa)
    cai = n_queda(tarefa, incl, z_pelve, z_chao_pelve, z_joelho, z_chao_joelho,
                  ATIVO.terminacao)
    # ⚠ torch.where, e não multiplicação: um NaN de um env fora da tarefa não pode vazar.
    return torch.where(mascara(env, tarefas), cai, torch.zeros_like(cai))


def caixa_perdida(env: ManagerBasedRlEnv, tarefas: tuple[str, ...], vira_andar: bool) -> torch.Tensor:
    """Invólucro de `n_caixa_perdida`. Lê `v3_perdeu_agora`; a chave `vira_andar` vem do cfg por `params` (S9, PD-27).

    ⚠ Uma fonte só da chave: a cadeia (`comando.cadeia`) lê o mesmo `cfg.k`, e este termo não lê o `ATIVO`.
    ⚠ `curriculo.mascara` é importado aqui dentro, pelo mesmo motivo de `queda`.
    """
    from g1_v3.curriculo import mascara

    cai = n_caixa_perdida(env.v3_perdeu_agora, vira_andar)
    # ⚠ torch.where, e não multiplicação: o mesmo motivo de `queda`.
    return torch.where(mascara(env, tarefas), cai, torch.zeros_like(cai))


def n_chegada(primeiro_contato, vz_ant, limite) -> torch.Tensor:
    """(E,) bool. A caixa tocou a laje (primeiro contato) descendo mais rápido que o limite do degrau.

    `vz_ant` é a vz da caixa no passo anterior (m/s, negativa na descida: `v3_vz_caixa_ant`). `limite` é o
    do degrau, m/s positivo: `recompensas.por_degrau(env, *Terminacao.chegada)`. Sem contato, não termina.
    """
    return primeiro_contato & (-vz_ant > limite)


def chegada(env: ManagerBasedRlEnv, tarefas: tuple[str, ...]) -> torch.Tensor:
    """Invólucro de `n_chegada`. Lê o `apoio_caixa` (caixa × laje) e o `v3_vz_caixa_ant`; o limite vem do degrau.

    Só LÊ o `v3_vz_caixa_ant`: o escritor é o `comando.cadeia`, no fim de cada passo, para todo env. Então o
    buffer tem a vz do passo anterior, que é o que a terminação julga (§6.4).
    ⚠ `compute_first_contact` devolve (E,P); o apoio tem um primário só, então lê a coluna 0.
    ⚠ `mascara` e `recompensas` são importados aqui dentro, como em `queda`.
    """
    from g1_v3 import recompensas
    from g1_v3.curriculo import mascara

    primeiro = env.scene["apoio_caixa"].compute_first_contact(dt=env.step_dt)[:, 0]
    limite = recompensas.por_degrau(env, *ATIVO.terminacao.chegada)
    cheg = n_chegada(primeiro, env.v3_vz_caixa_ant, limite)
    return torch.where(mascara(env, tarefas), cheg, torch.zeros_like(cheg))


def n_batente(q, centro, meio, frac_max, q_hip_yaw, hip_yaw_max, degrau, degrau_min) -> torch.Tensor:
    """(E,) bool. Termina se alguma das 29 juntas passa de `frac_max` do meio curso, ou se |hip_yaw| passa de
    `hip_yaw_max`; só com o degrau da tarefa ≥ `degrau_min` (S §10; §6.9: liga do degrau 1).

    ⚠ `>` estrito (P14): 1,0 exato no batente não termina; 1,01 termina. As 29 juntas, e não só as da
    perna (P13: E §3 "nenhuma junta chega ao limite"). `centro` e `meio` são (29,) ou (E,29): os limites
    duros do modelo. Os dois gatilhos são OU: a S §10 escreve "e", mas o robô falha se qualquer um passar.
    """
    fora = (potencial.curso(q, centro, meio) > frac_max).any(-1)
    yaw = (q_hip_yaw.abs() > hip_yaw_max).any(-1)
    return (fora | yaw) & (degrau >= degrau_min)


def batente(env: ManagerBasedRlEnv, tarefas: tuple[str, ...]) -> torch.Tensor:
    """Invólucro de `n_batente`. Lê os limites duros do modelo (centro = média, meio = metade da diferença,
    como `recompensas.limite_junta`) e o degrau da tarefa. Liga do degrau 1 em diante (§6.9), nas 4 tarefas.

    A S §15 pede ≤ 5 % de terminação nova: a contagem por junta sai no smoke 35.
    ⚠ `curriculo.mascara` é importado aqui dentro, pelo mesmo motivo de `queda`.
    """
    from g1_v3.curriculo import mascara

    robo = env.scene["robot"]
    lim = robo.data.joint_pos_limits  # (E,29,2) do modelo
    q = robo.data.joint_pos
    bat = n_batente(q, (lim[..., 0] + lim[..., 1]) / 2, (lim[..., 1] - lim[..., 0]) / 2,
                    ATIVO.terminacao.batente_frac, q[:, [_YAW_E, _YAW_D]], ATIVO.terminacao.hip_yaw_max,
                    env.v3_degrau, ATIVO.refino.degrau_batente)
    # ⚠ torch.where, e não multiplicação: o mesmo motivo de `queda`.
    return torch.where(mascara(env, tarefas), bat, torch.zeros_like(bat))
