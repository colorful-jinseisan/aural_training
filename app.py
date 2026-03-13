import streamlit as st
import numpy as np
import scipy.io.wavfile as wavf
import io
import random
import re
import time

# --- 1. 周波数と和音の定義 ---
NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
PIANO_NOTES = {}
KEY_TO_NOTE = {}

for n in range(16, 88):
    freq = 440.0 * (2.0 ** ((n - 49) / 12.0))
    note_index = (n + 8) % 12
    octave = (n + 8) // 12
    note_name = f"{NOTE_NAMES[note_index]}{octave}"
    PIANO_NOTES[note_name] = freq
    KEY_TO_NOTE[n] = note_name

CHORD_INTERVALS_3 = {
    'Major': [0, 4, 7], 'Minor': [0, 3, 7], 'Diminished (dim)': [0, 3, 6],
    'Augmented (aug)': [0, 4, 8], 'sus2': [0, 2, 7], 'sus4': [0, 5, 7]
}

CHORD_INTERVALS_4 = {
    'Major 7th (M7)': [0, 4, 7, 11], 'Minor 7th (m7)': [0, 3, 7, 10],
    'Dominant 7th (7)': [0, 4, 7, 10], 'Minor 7th flat 5 (m7b5)': [0, 3, 6, 10],
    'Diminished 7th (dim7)': [0, 3, 6, 9]
}

def generate_chord_notes(note_names, inversion=0, base_octave=4):
    n_notes = len(note_names)
    inversion = inversion % n_notes
    shifted_notes = note_names[inversion:] + note_names[:inversion]
    
    result = []
    current_octave = base_octave
    prev_index = NOTE_NAMES.index(shifted_notes[0])
    result.append(f"{shifted_notes[0]}{current_octave}")
    
    for note in shifted_notes[1:]:
        idx = NOTE_NAMES.index(note)
        if idx <= prev_index:
            current_octave += 1
        result.append(f"{note}{current_octave}")
        prev_index = idx
    return result

def get_chord_options(mode, step_choice):
    if mode == "3和音モード (コード当て)":
        allowed = ['Major', 'Minor']
        if any(s in step_choice for s in ["ステップ2", "ステップ3", "ステップ4"]):
            allowed += ['Diminished (dim)', 'Augmented (aug)']
        if "ステップ4" in step_choice:
            allowed += ['sus2', 'sus4']
        return allowed
    elif mode == "4和音モード (セブンス当て)":
        allowed = ['Major 7th (M7)', 'Minor 7th (m7)', 'Dominant 7th (7)']
        if any(s in step_choice for s in ["ステップ2", "ステップ3"]):
            allowed += ['Minor 7th flat 5 (m7b5)', 'Diminished 7th (dim7)']
        return allowed
    return []

# --- 2. ピアノ風の音声データを生成 (倍音追加・スマホ低音対応版) ---
def create_sequence_audio_bytes(sequence_frequencies, duration_per_chord=2.0, gap_duration=0.6, sample_rate=44100):
    all_waves = []
    gap_wave = np.zeros(int(gap_duration * sample_rate)) 
    
    for frequencies in sequence_frequencies:
        t = np.linspace(0, duration_per_chord, int(sample_rate * duration_per_chord), False)
        wave = np.zeros_like(t)
        
        for freq in frequencies:
            # 基本の倍音構成
            a1 = 1.0   # 基音（元の音）
            a2 = 0.5   # 2倍音（1オクターブ上）
            a3 = 0.25  # 3倍音（1オクターブ＋完全5度上）
            a4 = 0.10  # 4倍音（2オクターブ上）
            a5 = 0.0   # 5倍音（通常は鳴らさない）
            
            # --- スマホスピーカー対策（ミッシング・ファンダメンタル効果） ---
            # C4(約261Hz)より低い音の場合、倍音を極端にブーストして脳に低音を錯覚させる
            if freq < 261.63:
                boost = 261.63 / freq # 音が低くなるほどこの数値が大きくなる
                a2 = min(1.2, a2 * (boost ** 0.7))
                a3 = min(0.9, a3 * (boost ** 0.8))
                a4 = min(0.6, a4 * (boost ** 0.9))
                a5 = min(0.4, 0.05 * (boost ** 1.0)) # 低音の時だけ5倍音も追加
                
            note_wave = (
                a1 * np.sin(2 * np.pi * freq * t) +
                a2 * np.sin(2 * np.pi * freq * 2 * t) +
                a3 * np.sin(2 * np.pi * freq * 3 * t) +
                a4 * np.sin(2 * np.pi * freq * 4 * t) +
                a5 * np.sin(2 * np.pi * freq * 5 * t)
            )
            
            # 倍音を追加した分、波形の形が崩れないように全体をならす
            note_wave = note_wave / (a1 + a2 + a3 + a4 + a5)
            
            # --- 全体の音量補正（イコライザー） ---
            vol_comp = (440.0 / freq) ** 0.9
            vol_comp = max(0.6, min(vol_comp, 3.0))
            note_wave = note_wave * vol_comp
            
            # エンベロープ処理
            attack_time = 0.02
            attack_samples = int(attack_time * sample_rate)
            envelope = np.ones_like(t)
            if attack_samples > 0:
                envelope[:attack_samples] = np.linspace(0, 1, attack_samples)
            decay_rate = 3.0 
            envelope[attack_samples:] = np.exp(-decay_rate * (t[attack_samples:] - attack_time))
            wave += note_wave * envelope
            
        if len(frequencies) > 0:
            wave = (wave / len(frequencies)) * 0.4
            
            max_amplitude = np.max(np.abs(wave))
            if max_amplitude > 0.95:
                wave = (wave / max_amplitude) * 0.95
                
        all_waves.append(wave)
        
    final_wave = []
    for i, w in enumerate(all_waves):
        final_wave.append(w)
        if i < len(all_waves) - 1:
            final_wave.append(gap_wave) 
            
    final_wave = np.concatenate(final_wave)
    audio_data = np.int16(final_wave * 32767)
    
    virtual_file = io.BytesIO()
    wavf.write(virtual_file, sample_rate, audio_data)
    return virtual_file.getvalue()

@st.cache_data
def get_cheat_audios():
    audios = {}
    for note in NOTE_NAMES:
        freq = PIANO_NOTES[f"{note}4"]
        audios[note] = create_sequence_audio_bytes([[freq]], duration_per_chord=1.5)
    return audios

# --- 3. 状態管理 ---
if 'start_time' not in st.session_state:
    st.session_state.start_time = time.time()
if 'current_answer' not in st.session_state:
    st.session_state.current_answer = []
if 'audio_data' not in st.session_state:
    st.session_state.audio_data = None
if 'options' not in st.session_state:
    st.session_state.options = []
if 'actual_note' not in st.session_state:
    st.session_state.actual_note = []
if 'current_mode' not in st.session_state:
    st.session_state.current_mode = None
if 'current_seq_len' not in st.session_state:
    st.session_state.current_seq_len = 1

def generate_single_question(mode, step_choice):
    if mode == "単音モード":
        ans_full, freq = random.choice(list(PIANO_NOTES.items()))
        base_note = re.sub(r'\d+', '', ans_full)
        return [freq], base_note, ans_full
        
    elif mode == "2和音モード (2音当て)":
        root_key_num = random.randint(28, 52)
        interval = random.randint(1, 12)
        n1_full = KEY_TO_NOTE[root_key_num]
        n2_full = KEY_TO_NOTE[root_key_num + interval]
        return [PIANO_NOTES[n1_full], PIANO_NOTES[n2_full]], sorted([re.sub(r'\d+', '', n1_full), re.sub(r'\d+', '', n2_full)]), f"({n1_full}, {n2_full})"
        
    elif mode in ["3和音モード (コード当て)", "4和音モード (セブンス当て)"]:
        is_4_chord = mode == "4和音モード (セブンス当て)"
        allowed = get_chord_options(mode, step_choice)
        
        if is_4_chord:
            allow_inv = "ステップ3" in step_choice
            intervals_dict = CHORD_INTERVALS_4
            max_inv = 3
        else:
            allow_inv = "ステップ3" in step_choice or "ステップ4" in step_choice
            intervals_dict = CHORD_INTERVALS_3
            max_inv = 2

        root_idx = random.randint(0, 11)
        root_note = NOTE_NAMES[root_idx]
        qual = random.choice(allowed)
        intervals = intervals_dict[qual]
        
        chord_base_notes = [NOTE_NAMES[(root_idx + iv) % 12] for iv in intervals]
        inversion = random.randint(0, max_inv) if allow_inv else 0
        base_octave = random.randint(3, 4) 
        
        chord_notes_with_octave = generate_chord_notes(chord_base_notes, inversion, base_octave)
        frequencies = [PIANO_NOTES[n] for n in chord_notes_with_octave]
        
        base_notes_only = [re.sub(r'\d+', '', n) for n in chord_notes_with_octave]
        ans_dict = {'root': root_note, 'quality': qual, 'notes': base_notes_only}
        
        inv_txt = "基本形" if inversion == 0 else f"第{inversion}転回形"
        actual_txt = f"{root_note} {qual} / {inv_txt} ({', '.join(chord_notes_with_octave)})"
        
        return frequencies, ans_dict, actual_txt

def generate_new_question():
    mode = st.session_state.mode_select
    seq_len = st.session_state.seq_length
    st.session_state.current_mode = mode
    st.session_state.current_seq_len = seq_len
    
    step_choice = st.session_state.get('step_choice_3', "ステップ1") if "3和音" in mode else st.session_state.get('step_choice_4', "ステップ1")
    st.session_state.options = get_chord_options(mode, step_choice)
    
    seq_freqs, answers, actuals = [], [], []
    for _ in range(seq_len):
        freqs, ans, act = generate_single_question(mode, step_choice)
        seq_freqs.append(freqs)
        answers.append(ans)
        actuals.append(act)
        
    st.session_state.audio_data = create_sequence_audio_bytes(seq_freqs)
    st.session_state.current_answer = answers
    st.session_state.actual_note = actuals

@st.fragment(run_every=1)
def show_timer():
    elapsed_seconds = int(time.time() - st.session_state.start_time)
    m, s = divmod(elapsed_seconds, 60)
    st.markdown(f"**⏱️ プレイ時間:** {m}分 {s:02}秒")

# --- 4. 画面描画（UI）とロジック ---
col_title, col_time = st.columns([3, 1])
with col_title:
    st.title("聴音ゲーム")
with col_time:
    show_timer() 

# モード選択にチートシートを追加
mode_options = [
    "単音モード", 
    "2和音モード (2音当て)", 
    "3和音モード (コード当て)", 
    "4和音モード (セブンス当て)", 
    "チートシート (音の確認)"
]
selected_mode = st.radio("出題モード", mode_options, horizontal=True, key="mode_select")

st.divider()

# ----------------------------------------------------
# 分岐: チートシートが選ばれた場合
# ----------------------------------------------------
if selected_mode == "チートシート (音の確認)":
    st.subheader("🎹 1オクターブの基準音 (C4〜B4)")
    st.write("聴音で行き詰まったら、ここから音の高さと名前を確認して耳をリセットしましょう！")
    
    cheat_audios = get_cheat_audios()
    
    # 修正ポイント：3音ずつグループにして行（row）を作るように変更
    for i in range(0, len(NOTE_NAMES), 3):
        cols = st.columns(3)
        for j in range(3):
            if i + j < len(NOTE_NAMES):
                note = NOTE_NAMES[i + j]
                with cols[j]: 
                    st.markdown(f"**{note}**")
                    st.audio(cheat_audios[note], format="audio/wav")


# ----------------------------------------------------
# 分岐: それ以外のゲームモードが選ばれた場合
# ----------------------------------------------------
else:
    # --- ゲーム設定（出題数・難易度） ---
    col_set1, col_set2 = st.columns(2)
    with col_set1:
        st.radio("連続出題数", [1, 2, 3, 4], format_func=lambda x: "1音 (通常)" if x==1 else f"{x}連続", horizontal=True, key="seq_length")
    with col_set2:
        if selected_mode == "3和音モード (コード当て)":
            st.selectbox("レベルを選択してください", [
                "ステップ1 (Major, Minor / 基本形のみ)", "ステップ2 (+ Diminished, Augmented / 基本形のみ)",
                "ステップ3 (+ 転回形)", "ステップ4 (+ sus2, sus4 / 転回形あり)"
            ], key="step_choice_3")
        elif selected_mode == "4和音モード (セブンス当て)":
            st.selectbox("レベルを選択してください", [
                "ステップ1 (M7, m7, 7 / 基本形のみ)", "ステップ2 (+ m7b5, dim7 / 基本形のみ)", "ステップ3 (+ 転回形あり)"
            ], key="step_choice_4")

    if st.button("新しい問題を出題！", type="primary"):
        generate_new_question()

    st.divider()

    # --- 解答欄の表示 ---
    # （現在のモードと出題された問題のモードが一致している時だけ解答欄を表示）
    if st.session_state.audio_data is not None and st.session_state.current_mode == selected_mode:
        st.subheader("🔊 音を聴いて答えよう")
        st.audio(st.session_state.audio_data, format="audio/wav")
        
        seq_len = st.session_state.current_seq_len
        user_choices = []
        
        if st.session_state.current_mode == "単音モード":
            for i in range(seq_len):
                label = f"【{i+1}音目】この音は何ですか？" if seq_len > 1 else "この音は何ですか？"
                user_choices.append(st.pills(label, NOTE_NAMES, key=f"ans_single_{i}"))
                    
        elif st.session_state.current_mode == "2和音モード (2音当て)":
            for i in range(seq_len):
                if seq_len > 1: st.write(f"**【{i+1}和音目】**")
                a1 = st.pills("音 1", NOTE_NAMES, key=f"ans_2c_1_{i}")
                a2 = st.pills("音 2", NOTE_NAMES, key=f"ans_2c_2_{i}")
                user_choices.append([a1, a2])
                
        elif st.session_state.current_mode in ["3和音モード (コード当て)", "4和音モード (セブンス当て)"]:
            num_notes = 3 if "3和音" in st.session_state.current_mode else 4
            
            for i in range(seq_len):
                if seq_len > 1: st.write(f"**【{i+1}和音目】**")
                
                ans_tab1, ans_tab2 = st.tabs(["🎵 コード名で答える", "🎹 構成音で答える"])
                
                with ans_tab1:
                    r = st.pills("ルート音", NOTE_NAMES, key=f"ans_chord_r_{i}")
                    q = st.radio("コードの種類", st.session_state.options, horizontal=True, key=f"ans_chord_q_{i}")
                    
                with ans_tab2:
                    st.caption("鳴っている音をすべて選んでください（順不同）")
                    note_ans = []
                    for j in range(num_notes):
                        note_ans.append(st.pills(f"音 {j+1}", NOTE_NAMES, key=f"ans_chord_n_{i}_{j}"))
                            
                user_choices.append({
                    'chord_ans': {'root': r, 'quality': q},
                    'notes_ans': note_ans
                })

        # --- 回答ボタン ---
        st.write("") 
        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            ans_button = st.button("回答する", type="primary", use_container_width=True)
        with col_btn2:
            if st.button("次の問題に行く ⏭️", use_container_width=True):
                generate_new_question()
                st.rerun()

        # --- 判定処理 ---
        if ans_button:
            is_complete = True
            is_correct = True
            
            for i in range(seq_len):
                ans = user_choices[i]
                correct = st.session_state.current_answer[i]
                
                if st.session_state.current_mode == "単音モード":
                    if ans is None: is_complete = False
                    elif ans != correct: is_correct = False
                    
                elif st.session_state.current_mode == "2和音モード (2音当て)":
                    if None in ans: is_complete = False
                    elif sorted(ans) != correct: is_correct = False
                    
                else:
                    ans_chord = ans['chord_ans']
                    ans_notes = ans['notes_ans']
                    
                    chord_filled = (ans_chord['root'] is not None and ans_chord['quality'] is not None)
                    notes_filled = all(n is not None for n in ans_notes)
                    
                    if not chord_filled and not notes_filled:
                        is_complete = False 
                    else:
                        is_this_chord_correct = False
                        if chord_filled:
                            if ans_chord['root'] == correct['root'] and ans_chord['quality'] == correct['quality']:
                                is_this_chord_correct = True
                        if notes_filled:
                            if sorted(ans_notes) == sorted(correct['notes']):
                                is_this_chord_correct = True
                        if not is_this_chord_correct:
                            is_correct = False

            if not is_complete:
                st.warning("すべての項目を選択してください！（未選択の項目があります）")
            else:
                actual_text = " ➡️ ".join(st.session_state.actual_note) 
                if is_correct:
                    st.success(f"大正解！🎉 \n\n鳴っていたのは\n\n**{actual_text}**\n\nでした！")
                else:
                    st.error(f"残念！\n\n正解は\n\n**{actual_text}**\n\nでした。")
