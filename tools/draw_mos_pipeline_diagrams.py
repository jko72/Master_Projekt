#!/usr/bin/env python3
"""Export the four implemented MOS pipelines as detailed, verified SVG/PNG figures."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'tools')]

VARIANTS = {
    'A': ('Current/History mit Cross-Attention', 'A_current_history_cross_attention',
          'mos_semanticKitti_temporal_e2e_mfmos_motion.yaml', 2, 5),
    'B': ('Current/History ohne Cross-Attention', 'B_current_history_concat_mlp',
          'mos_semanticKitti_temporal_e2e_no_ca_mfmos_motion_1gpu.yaml', 2, 5),
    'C': ('Residualstapel ohne Cross-Attention', 'C_residual_stack',
          'mos_semanticKitti_residual_stack_mfmos_motion.yaml', 1, 8),
    'D': ('Residuals mit Cross-Attention', 'D_residual_cross_attention',
          'mos_semanticKitti_residual_attention_mfmos_motion.yaml', 8, 1),
}
BLUE, GREEN, PURPLE, ORANGE, GRAY = '#2463a6', '#227857', '#7550a6', '#bb7424', '#526276'


def verify_shapes():
    """One CPU inference per variant at full resolution; no dataset or Slurm job."""
    import torch
    import yaml
    from mos_models import build_mos_model
    from models.range_view_local_temporal_attention import local_candidates
    torch.set_num_threads(2)
    report = {'verification_batch_per_gpu': 1, 'height': 64, 'width': 2048, 'variants': {}}
    configs = {}
    for key, (_, _, filename, n, channels) in VARIANTS.items():
        cfg = yaml.safe_load((ROOT/'src/configs'/filename).read_text())
        assert cfg['mos_model_params']['backbone_variant'] == 'mfmos_motion'
        assert (cfg['model_params']['grid_height'], cfg['model_params']['grid_width']) == (64, 2048)
        configs[key] = cfg
        model = build_mos_model(cfg).eval()
        observed, handles = {}, []
        def capture(name):
            def hook(_module, args, output):
                observed[name] = {
                    'inputs': [list(a.shape) for a in args if isinstance(a, torch.Tensor)],
                    'outputs': [list(a.shape) for a in (output if isinstance(output, tuple) else (output,))],
                }
            return hook
        for name in ('down_cntx','res_block1','res_block2','res_block3','res_block4','res_block5'):
            handles.append(getattr(model.encoder,name).register_forward_hook(capture('encoder.'+name)))
        for i in range(1,5):
            block = getattr(model.decoder,'up_block'+str(i))
            handles.append(block.register_forward_hook(capture('decoder.up_block'+str(i))))
            handles.append(block.pixel_shuffle.register_forward_hook(capture(f'decoder.up{i}.pixelshuffle')))
            handles.append(block.conv1.register_forward_hook(capture(f'decoder.up{i}.first_conv')))
        handles.append(model.decoder.logits.register_forward_hook(capture('decoder.logits')))
        if hasattr(model,'temporal'):
            handles.append(model.temporal.change[0].register_forward_hook(capture('fusion.first_conv')))
            handles.append(model.temporal.register_forward_hook(capture('fusion')))
        if key in ('A','B'):
            x = torch.zeros(1,2,5,64,2048)
            valid = torch.ones(1,2,64,2048,dtype=torch.bool)
            dt = torch.tensor([[-.8,0.]])
        else:
            x = torch.zeros(1,8,64,2048)
            valid = torch.ones_like(x,dtype=torch.bool)
            dt = torch.tensor([[1,4,7,10,13,16,19,22.]],dtype=torch.float32)
        with torch.inference_mode():
            logits = model(x,valid,dt)
        for handle in handles: handle.remove()
        assert observed['encoder.down_cntx']['inputs'][0] == [n,channels,64,2048]
        assert observed['encoder.down_cntx']['outputs'][0] == [n,32,64,2048]
        for i,(c,h,w) in enumerate(((64,32,512),(128,16,128),(256,8,32),(256,4,8)),1):
            block = observed[f'encoder.res_block{i}']['outputs']
            assert block == [[n,c,h,w],[n,c,h*2,w*4]], (key,i,block)
        assert observed['encoder.res_block5']['outputs'][0] == [n,256,4,8]
        for i,(ps,cat,out,h,w) in enumerate(((32,288,128,8,32),(16,272,128,16,128),
                                           (16,144,64,32,512),(8,72,32,64,2048)),1):
            assert observed[f'decoder.up{i}.pixelshuffle']['outputs'][0] == [1,ps,h,w]
            assert observed[f'decoder.up{i}.first_conv']['inputs'][0] == [1,cat,h,w]
            assert observed[f'decoder.up_block{i}']['outputs'][0] == [1,out,h,w]
        assert list(logits.shape) == [1,2,64,2048] and torch.isfinite(logits).all()
        if key in ('A','D'):
            histories = 1 if key == 'A' else 7
            assert observed['fusion']['inputs'][:2] == [[1,256,4,8],[1,histories,256,4,8]]
            assert observed['fusion.first_conv']['inputs'][0] == [1,326,4,8]
            candidates = local_candidates(torch.ones(1,histories,1,4,8),1)
            assert list(candidates.shape) == [1,32,histories*9,1]
            observed['attention_layout'] = dict(heads=8,head_dimension=32,positions=32,
                history_candidates=histories*9,candidates_with_null=histories*9+1,
                scores=[1,32,histories*9+1,8],softmax_dimension=2)
        elif key == 'B':
            assert observed['fusion.first_conv']['inputs'][0] == [1,512,4,8]
        report['variants'][key] = dict(config=filename, input=list(x.shape), valid=list(valid.shape),
            offset_or_dt=list(dt.shape), output=list(logits.shape), hooks=observed,
            parameters=sum(p.numel() for p in model.parameters()),
            config_sha256=hashlib.sha256((ROOT/'src/configs'/filename).read_bytes()).hexdigest())
        print(f'{key}: verified full-resolution forward; encoder batch={n}, output={list(logits.shape)}',flush=True)
        del model,logits,x,valid,dt
    sources = ('src/mos_models/salsanext_parts.py','src/mos_models/salsanext_temporal_e2e.py',
               'src/mos_models/salsanext_residual.py','src/models/range_view_local_temporal_attention.py',
               'src/models/bottleneck_concat_fusion.py','src/helper/temporal_e2e_input.py',
               'src/mfmos_residual_dataset.py')
    report['source_sha256'] = {p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources}
    return report,configs


def draw_variant(key,cfg,outdir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    matplotlib.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none',
                                 'pdf.fonttype':42,'font.size':11})
    title,stem,filename,mult,in_channels = VARIANTS[key]
    fig,ax = plt.subplots(figsize=(28,27))
    fig.patch.set_facecolor('#f6f8fc')
    fig.subplots_adjust(left=0,right=1,bottom=0,top=1)
    ax.set(xlim=(0,28),ylim=(0,27));ax.axis('off')
    extents, containers = [], []
    def label(x,y,text,size=11,color=GRAY,weight='normal',mono=False,ha='left',va='top'):
        item=ax.text(x,y,text,fontsize=size,color=color,weight=weight,ha=ha,va=va,
                     fontfamily='DejaVu Sans Mono' if mono else 'DejaVu Sans',linespacing=1.35,zorder=5)
        extents.append(item)
        return item
    def box(x,y,w,h,heading,lines,color=BLUE,fill='white',size=11.4):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.035,rounding_size=0.12',
                                   facecolor=fill,edgecolor=color,linewidth=1.3,zorder=3))
        items=[label(x+.20,y+h-.18,heading,13,color,'bold')]
        if lines:
            items.append(label(x+.20,y+h-.57,'\n'.join(lines),size,'#23354b',mono=True))
        containers.append((x,y,w,h,items))
    def arrow(points,color=BLUE,dashed=False,width=1.65):
        for i,(a,b) in enumerate(zip(points,points[1:])):
            ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>' if i==len(points)-2 else '-',
                mutation_scale=13,color=color,linewidth=width,linestyle='--' if dashed else '-',zorder=2,
                shrinkA=0,shrinkB=0))
    label(.8,26.38,f'{key}  |  {title}',25,'#18304c','bold')
    label(.8,25.76,'Implementierte Pipeline • MF-MOS-Motion-Backbone • alle Tensoren pro GPU • H=64, W=2048',13)
    batch = cfg['mos_train_params']['batch_size']
    acc = cfg['mos_train_params']['gradient_accumulation']
    gpu = 1 if key=='B' else 2
    label(.8,25.35,f'B = Microbatch je GPU (aktuell {batch}); global: {gpu} GPU × {batch} × Accumulation {acc} = {gpu*batch*acc}. '
          f'Encoder intern: N={mult}B (= {mult*batch}).',12)
    origin = 'Current' if key in ('A','B') else ('gemeinsamer Stapel' if key=='C' else 'Query-Residual o=1')
    if key in ('A','B'):
        input_lines=['History t−0,8 s + Current t; Kanalfolge:',
            '(x, y, z, Range, Intensität), normalisiert',
            'X: [B,2,5,64,2048]  (History zuerst)',
            'valid: [B,2,64,2048]; dt: [B,2]',
            'dt = [−0,8; 0] Sekunden',
            'Reshape für Encoder: [2B,5,64,2048]']
    elif key=='C':
        input_lines=['Ein Residualset; gemeinsamer Anker t',
            'X: [B,8,64,2048] (8 Residualkanäle)',
            'valid: [B,8,64,2048]; offsets: [B,8]',
            'Ungültige Residualwerte werden 0',
            'Kein Range-/XYZ-/Intensitäts-Input',
            'Encoder direkt: [B,8,64,2048]']
    else:
        input_lines=['Ein Residualset; gemeinsamer Anker t',
            'X: [B,8,64,2048]; valid gleiche Form',
            'Ungültige Residualwerte werden 0',
            'Reshape: [8B,1,64,2048]',
            'Ein geteilter Encoder für alle 8 Bilder',
            'Kein Range-/XYZ-/Intensitäts-Input']
    box(.8,21.0,6.3,3.2,'1  Netzwerkeingabe',input_lines,size=10.7)
    if key!='C':
        arrow([(.8,22.0),(.36,22.0),(.36,5.1),(.8,5.1)],GRAY,True,width=1.2)
        text=label(.15,13.5,('valid → Pool-Masken; offsets → relative Lags' if key=='D' else
                            'valid → Pool-Masken; dt → Fusion' if key=='A' else
                            'valid → Pool-Masken; dt → Validierung'),9.5,GRAY,ha='center',va='center')
        text.set_rotation(90)
    box(9.7,21.0,6.3,3.2,'6  MOS-Ziel, Loss und Training',[
        'Ziel Y_t: [B,64,2048] vom Current-Scan',
        '0 = statisch; 1 = bewegt; −1 = ignoriert',
        'Loss: gewichtete CE(Logits,Y_t)',
        '    + Lovász(softmax(Logits),Y_t), λ=1',
        'Loss: Skalar → Backprop durch alle',
        'genutzten Zweige; SGD, LR 0,01',
        'MOS-Input erhält keine Ziel-Labels'],color='#a4464c',size=10.7)
    label(.8,20.25,'2  EIN ENCODER FÜR DEN STAPEL  ↓' if key=='C' else '2  GETEILTER ENCODER  ↓',13,BLUE,'bold')
    label(9.7,20.25,'5  GEMEINSAMER DECODER  ↑',13,GREEN,'bold')
    ys=[18.0,15.7,13.4,11.1,8.8,6.5]
    box(.8,ys[0],6.3,1.65,'Ein ResContextBlock',[
        f'[N,{in_channels},64,2048] → [N,32,64,2048]',
        '1×1-Shortcut + zwei 3×3-Convs',
        'Keine räumliche Verkleinerung'],size=11.1)
    stage_specs=[(64,64,2048,32,512),(128,32,512,16,128),
                 (256,16,128,8,32),(256,8,32,4,8)]
    for i,(c,h,w,ph,pw) in enumerate(stage_specs,1):
        box(.8,ys[i],6.3,1.65,f'ResBlock {i}  /  Skip S{i-1}',[
            f'vor Pool (Skip): [N,{c},{h},{w}]',
            f'AvgPool 2×4 → [N,{c},{ph},{pw}]',
            'Dropout vor Pool: '+('aus' if i==1 else 'p=0,2; Skip vorher abgegriffen')],size=10.9)
    box(.8,ys[5],6.3,1.65,'ResBlock 5  /  Bottleneck',[
        '[N,256,4,8] → [N,256,4,8]',
        'Kein Pooling; Dropout p=0,2',
        'Kein Reshape; N=B bleibt die Batchachse' if key=='C' else
        'Frame-/Residualachse danach herstellen'],size=10.9)
    arrow([(3.95,21.0),(3.95,19.65)])
    for y1,y2 in zip(ys,ys[1:]):arrow([(3.95,y1),(3.95,y2+1.65)])
    decoder=[(8.8,1,32,256,288,128,8,32),
             (11.1,2,16,256,272,128,16,128),
             (13.4,3,16,128,144,64,32,512),
             (15.7,4,8,64,72,32,64,2048)]
    for y,i,ps,sc,cat,c,h,w in decoder:
        box(9.7,y,6.3,1.65,f'UpBlock {i}  /  Skip S{4-i}',[
            f'Pixelshuffle 2×4: [B,{ps},{h},{w}]',
            f'Concat + Skip {sc} ch → [B,{cat},{h},{w}]',
            f'Conv-Refinement → [B,{c},{h},{w}]'],color=GREEN,size=10.9)
    box(9.7,6.5,6.3,1.65,'4  Decoder-Eingang',[
        '[B,256,4,8]',
        'Skips ausschließlich aus: '+origin,
        'Keine History-/Kontext-Skips im Decoder'],color=GREEN,size=10.7)
    for low,high in zip((6.5,8.8,11.1,13.4),(8.8,11.1,13.4,15.7)):
        arrow([(12.85,low+1.65),(12.85,high)],GREEN)
    box(9.7,18.0,6.3,1.65,'1×1-Klassifikator 32 → 2',[
        'Logits: [B,2,64,2048]',
        'softmax → zwei Klassenwahrscheinlichkeiten',
        'argmax → MOS-Maske [B,64,2048]'],color=GREEN,size=10.6)
    arrow([(12.85,17.35),(12.85,18.0)],GREEN)
    arrow([(12.85,19.65),(12.85,21.0)],'#a4464c')
    skip_dims=[(64,64,2048),(128,32,512),(256,16,128),(256,8,32)]
    for i,(c,h,w) in enumerate(skip_dims):
        y=ys[i+1]+.825
        arrow([(7.1,y),(9.7,y)],ORANGE,True)
        label(8.4,y+.49,f'S{i} aus {"Current" if key in ("A","B") else ("Stapel" if key=="C" else "Query")}',9.5,ORANGE,'bold',ha='center')
        label(8.4,y+.22,f'[B,{c},{h},{w}]',9.3,ORANGE,mono=True,ha='center')
    if key=='C':
        bridge_title='3  Keine temporale Fusion'
        bridge_lines=['Bottleneck direkt zum Decoder; alle acht Residualkanäle wurden bereits gemeinsam verarbeitet.',
                      'Offsets werden validiert, aber nicht als explizites Zeit-Embedding eingespeist.']
    elif key=='B':
        bridge_title='3  Pointwise-Fusion: Concat-MLP  •  Detail rechts'
        bridge_lines=['Reshape: [B,2,256,4,8] → History + Current; gamma: [1,256,1,1], Startwert 0,001.',
                      'F = Current + gamma × MLP(Current, maskierte History) × Current-Maske.']
    else:
        bridge_title='3  Lokale Cross-Attention  •  Detail rechts'
        bridge_lines=[('Reshape: [B,2,256,4,8] → Current als Query; eine History als Kontext.' if key=='A' else
                       'Reshape: [B,8,256,4,8] → Residual o=1 als Query; übrige sieben als Kontext.'),
                      'F = Query-Feature + gamma × Update × Query-Gültigkeit; gamma startet bei 0,001.']
    if key in ('A','B'):
        bridge_lines.append('Skip-Auswahl: [N,C,h,w] → [B,2,C,h,w] → Index 1 (Current); History-Skips nicht verwendet.')
    elif key=='D':
        bridge_lines.append('Skip-Auswahl: [N,C,h,w] → [B,8,C,h,w] → Index 0 (o=1); Kontext-Skips nicht verwendet.')
    box(.8,4.4,15.2,1.4,bridge_title,bridge_lines,color=PURPLE,size=11.0)
    arrow([(3.95,6.5),(3.95,5.8)],PURPLE)
    arrow([(12.85,5.8),(12.85,6.5)],PURPLE)

    # Right-hand inset: explicit tensors inside fusion or residual preparation.
    ax.add_patch(FancyBboxPatch((17.1,10.3),10.1,13.9,boxstyle='round,pad=0.03,rounding_size=0.14',
        facecolor='#eee9f7' if key!='C' else '#eaf0f7',edgecolor=PURPLE if key!='C' else BLUE,linewidth=1.0,zorder=0))
    label(17.4,23.9,'FUSION IM DETAIL' if key!='C' else 'RESIDUAL-INPUT UND GEMEINSAME VERARBEITUNG',14,PURPLE if key!='C' else BLUE,'bold')
    if key in ('A','D'):
        L=1 if key=='A' else 7;K=9*L+1
        details=[
            ('Query und Kontext',[
                'Q₀: [B,256,4,8]; '+f'Kontext: [B,{L},256,4,8]',
                '4×8 = 32 Query-Positionen; 8 Heads mit je 32 Kanälen']),
            ('Projektionen, räumliche Kandidaten und Zeit',[
                'Q/K/V: getrennte 1×1-Convs 256→256; Compare: geteilt 256→64',
                f'3×3-Fenster je Kontextbild: {L}×9 = {9*L} Kandidaten pro Position',
                'K erhält Linear(Δy, Δx, Δt): 3→256; Azimut zyklisch']),
            ('Gültigkeitsmaske + lernbarer Null-Kandidat',[
                f'K/V nach Fenster und Null: [B,32,{K},8,32]',
                f'Q: [B,32,8,32]; Compare-Bank: [B,32,{K},64]',
                'Ungültige Kandidaten und äußere Elevation werden gesperrt.',
                'Null-K/V/Compare sind lernbar; Null bleibt immer gültig.']),
            ('Attention-Gewichte und aggregierter Kontext',[
                f'Scores = Q·K / sqrt(32): [B,32,{K},8]',
                f'Softmax über {K} Kandidaten, getrennt für jeden Head',
                'gewichtete Summe von V → Kontext [B,256,4,8]']),
            ('Feature-Vergleich und sechs Statistiken',[
                'Head-Mittelgewichte mischen Compare-Features (64 Kanäle)',
                'Differenz = Compare(Query) − gemischter Compare-Kontext',
                'Stats: Null, Best-Match, E[Δy], E[Δx], E[Δt], Entropie']),
            ('Update-Netzwerk: 326 → 256 → 256',[
                'Concat: Kontext 256 + Differenz 64 + Stats 6 = 326 Kanäle',
                '[B,326,4,8] → Conv1×1 → GELU → Conv1×1',
                'Update: [B,256,4,8]']),
            ('Residualer Current-/Query-Pfad zum Decoder',[
                'F = Q₀ + gamma × Update × M_query; F: [B,256,4,8]',
                ('M_query = gepoolte Current-Maske' if key=='A' else
                 'M_query = ODER der gepoolten Masken aller 8 Residuals'),
                'Decoder-Skips kommen nur vom ausgewählten Query-Bild']),
        ]
    elif key=='B':
        details=[
            ('Aufteilen nach dem gemeinsamen Encoder',[
                '[2B,256,4,8] → [B,2,256,4,8]',
                'Index 0: History; Index 1: Current; je [B,256,4,8]']),
            ('History-Gültigkeit anwenden',[
                'M_h: [B,1,4,8]; ungültige History-Features werden 0',
                'Maskierte History H*: [B,256,4,8]']),
            ('Konkatenation entlang der Kanalachse',[
                'Concat(Current, H*) → [B,512,4,8]',
                'Keine zusätzliche Masken-, Zeit- oder Residualachse']),
            ('Lernbare Fusion an jeder Rasterposition',[
                'Conv1×1: 512→256 → GELU → Conv1×1: 256→256',
                'Update Δ: [B,256,4,8]; keine räumliche Nachbarsuche']),
            ('Direkten Current-Pfad erhalten',[
                'F = Current + gamma × Δ × M_current',
                'gamma: [1,256,1,1], Initialisierung 0,001',
                'F: [B,256,4,8]; Current-Skips unverändert']),
            ('Fester Zeitabstand, keine Attention',[
                'dt = [−0,8;0] wird validiert; kein Zeit-Embedding',
                'Kein Q/K/V, kein Softmax, kein Null-Token, kein CB-Gate',
                'Genau eine History; kein temporales Offset-Sampling']),
            ('Was die History-Maskierung bedeutet',[
                'Ohne History kann das MLP noch Current + Bias nutzen.',
                'History maskieren ≠ gesamtes Fusionsmodul umgehen.',
                'Gradient- und MOS-Probes messen beide Eingabezweige.']),
        ]
    else:
        details=[
            ('Residualdefinition mit gemeinsamem Anker t',[
                'R(t,o) = |r_t − r_(t−o → t)| / r_t',
                'Ein Residual ist [H,W]; im Batch ein Kanal [B,1,H,W]']),
            ('Vergangene Punktwolke in Current-Koordinaten',[
                'T = inv(Pose_t) @ Pose_(t−o), LiDAR-kalibrierte Posen',
                'Vergangene Punkte transformieren, dann separat projizieren']),
            ('MF-MOS-Projektion und Residual-Gültigkeit',[
                '2 < Range < 50 m vor der Projektion; nächster Punkt je Pixel',
                '64×2048, FOV +3°/−25°; beide Projektionen müssen gültig sein',
                'Ungültige Residualwerte: 0 plus separate boolesche Maske']),
            ('Acht Residuals auswählen und stapeln',[
                'o = [1,2,3,4,5,6,7,8]          p_train = 0,50',
                'o = [1,3,5,7,9,11,13,15]       p_train = 0,25',
                'o = [1,4,7,10,13,16,19,22]     p_train = 0,25']),
            ('Gemeinsamer Achtkanal-Input',[
                'X: [B,8,64,2048]; kein Reshape zu 8B',
                'Erste 1×1-Conv mischt alle acht Kanäle: 8→32',
                'Alle Encoder-Stufen und Skips gehören dem gemeinsamen Stapel']),
            ('Kein zusätzlicher Current-Range-Zweig',[
                'Kein Query/K/V, kein Zeit-Embedding, keine Attention',
                'Die Kanalreihenfolge kodiert die Residual-Slots implizit.',
                'Im Training: Rohscan für Projektion/Labels; Residualcache vorab.']),
            ('Training und Validierung',[
                '8.379 Trainingsziele aus dem MF-MOS-Manifest',
                'Validierung: Sequenz 08, 4.071 Frames, immer dritte Offsetgruppe',
                'Relative Residualwerte, keine XYZRI-Kanalnormalisierung']),
        ]
    for i,(heading,lines) in enumerate(details):
        y=21.78-i*1.71
        box(17.4,y,9.5,1.40,heading,lines,color=PURPLE if key!='C' else BLUE,size=10.6)
        if i<6:arrow([(22.15,y),(22.15,y-.31)],PURPLE if key!='C' else BLUE,width=1.3)

    if key in ('A','B'):
        notes=[
            'History-Punkte werden mit inv(Pose_t) @ Pose_(t−8) ausgerichtet.',
            'Beide Scans separat im Current-Koordinatensystem projizieren.',
            'XYZRI-Kanäle mit paper_normalization standardisieren.',
            'Fehlende History: Eingabe und Gültigkeitsmaske auf 0.',
            'valid [B,2,64,2048] → AdaptiveMaxPool → [B,2,1,4,8].',
            'Current: Index 1; History: Index 0. Diese Masken steuern die Fusion.',
            'Targets nur aus Current; kein History-MOS-Ziel.',
            'Training: 19.130 Ziele; Validierung Seq. 08: 4.071 Frames.',
            'Keine geometrische Augmentation, kein CB-Gate, kein Movable-Head.',
            'Alle Encoder-Bilder laufen gemeinsam durch BatchNorm/Dropout.',
            'Geteilte Gewichte bedeuten einen Encoder, keine zwei Modelle.',
        ]
    else:
        notes=[
            'Jedes R(t,o) nutzt denselben aktuellen Scan als Anker.',
            'Vorab: T = inv(Pose_t) @ Pose_(t−o); vergangene Punkte ausrichten.',
            'R(t,o) = abs(r_t − r_(t−o→t)) / r_t; ungültige Residualwerte 0.',
            'Train: [1,2,3,4,5,6,7,8]         p=0,50',
            '       [1,3,5,7,9,11,13,15]      p=0,25',
            '       [1,4,7,10,13,16,19,22]     p=0,25',
            'Validierung: immer dritte Gruppe. Abstand o/10 Sekunden.',
            'Offsets: [B,8]; keine zweite Ankerzeit und kein zweiter Stapel.',
            ('valid wird nur vor dem gemeinsamen Encoder angewandt.' if key=='C' else
             'valid [B,8,H,W] → AdaptiveMaxPool → [B,8,1,4,8].'),
            ('Targets stammen aus Current, nicht aus einer Residual-Zielmaske.' if key=='C' else
             'Query = Slot 0 (o=1); Kontext = Slots 1..7; nur Query-Skips.'),
            ('Acht Kanäle werden zusammen gelernt; kein einzelnes Query-Bild.' if key=='C' else
             'Δt_i = −(o_i−o_0)/10: relative Residual-Lags, keine Ankerdifferenz.'),
            'Cache-Projektion: 2<r<50 m, +3°/−25° FOV, nearest-depth.',
            'Im Training: aktueller Rohscan für Projektion/Labels, kein Input-Kanal.',
            'Y_t stammt aus Current; Residual-Gültigkeit ist keine Zielmaske.',
            'Geteilte Encoder-Gewichte und gemeinsamer BN-Batch über N Bilder.',
            '8.379 Trainingsziele; 4.071 Val-Frames; keine Geometrie-Augmentation.',
        ]
    box(17.1,4.4,10.1,5.4,'Vorverarbeitung, Zeitbezug und Masken',notes,color=GRAY,fill='#eef2f7',size=10.8)
    label(.8,3.88,'MF-MOS-BLOCKDETAILS  •  Convs erhalten H/W; nur Pooling und Pixelshuffle ändern die räumliche Größe.',12,GRAY,'bold')
    box(.8,.85,8.45,2.65,'ResContextBlock (einmal)',[
        'Shortcut: Conv1×1(C_in→32) + LeakyReLU',
        'Hauptpfad ab Shortcut: Conv3×3(d=1) → Conv3×3(d=2)',
        'Je Conv: LeakyReLU, dann BatchNorm; Ausgabe: Summe',
        'Alle Zwischenfeatures: 32 Kanäle bei 64×2048',
        'Kein Pooling und kein Dropout im Context-Block'],color=GRAY,fill='#eef2f7',size=10.7)
    box(9.65,.85,8.45,2.65,'Encoder-ResBlock (C_out)',[
        'Shortcut: Conv1×1(C_in→C_out) + LeakyReLU',
        'Sequenziell: 3×3(d=1) → 3×3(d=2) → 2×2(d=2)',
        'Alle drei Ausgaben konkatenieren: 3C_out → Conv1×1',
        'LeakyReLU + BN; Shortcut addieren → Skip vor Dropout',
        'Pool-Pfad: optional Dropout → AvgPool2×4 (Padding 0)'],color=GRAY,fill='#eef2f7',size=10.7)
    box(18.5,.85,8.7,2.65,'Decoder-UpBlock (C_out)',[
        'Pixelshuffle: Kanäle /8; Höhe ×2; Breite ×4',
        'Skip anhängen → 3×3(d=1) → 3×3(d=2) → 2×2(d=2)',
        'Drei Conv-Ausgaben konkatenieren → Conv1×1: 3C→C',
        'Convs mit LeakyReLU + BN; UpBlock 1–3: Dropout 0,2',
        'Dropout nach Shuffle, Concat und Refinement; U4 ohne'],color=GRAY,fill='#eef2f7',size=10.7)
    label(.8,.46,'Konfiguration: '+filename+'   |   Blau: Encoder   Grün: Decoder   Violett: Fusion   Orange gestrichelt: ausgewählte Skips',10)
    # Reject clipped text instead of silently exporting misleading diagrams.
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    inv=ax.transData.inverted()
    for text in extents:
        bounds=text.get_window_extent(renderer).transformed(inv)
        assert bounds.x0>=0 and bounds.y0>=0 and bounds.x1<=28 and bounds.y1<=27, text.get_text()
    for x,y,w,h,items in containers:
        for text in items:
            bounds=text.get_window_extent(renderer).transformed(inv)
            assert bounds.x0>=x and bounds.y0>=y and bounds.x1<=x+w and bounds.y1<=y+h, text.get_text()
    # Save a vector original with selectable text plus a high-resolution raster.
    fig.savefig(outdir/(stem+'.svg'),facecolor=fig.get_facecolor())
    fig.savefig(outdir/(stem+'.png'),dpi=140,facecolor=fig.get_facecolor())
    plt.close(fig)


def pack_bundle(out):
    from zipfile import ZipFile, ZIP_DEFLATED
    files=[out/(stem+suffix) for _,stem,*_ in VARIANTS.values() for suffix in ('.svg','.png')]
    files += [out/'shapes_verified.json']
    if (out/'README.md').exists(): files.append(out/'README.md')
    with ZipFile(out/'mos_4_pipelines.zip','w',compression=ZIP_DEFLATED) as archive:
        for path in files: archive.write(path,path.name)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'docs/pipeline_diagrams')
    args=parser.parse_args()
    out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    report,configs=verify_shapes()
    (out/'shapes_verified.json').write_text(json.dumps(report,indent=2)+'\n')
    for key,cfg in configs.items():
        draw_variant(key,cfg,out)
        print('Exported',key,flush=True)
    pack_bundle(out)
    print(out)


if __name__=='__main__':main()
