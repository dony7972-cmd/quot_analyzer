import sys
import pandas as pd
import numpy as np
import io
import base64
from PIL import ImageGrab
import os
import openai
from datetime import datetime
import logging
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QComboBox, QLineEdit, QTextEdit, QFileDialog,
    QMessageBox, QInputDialog, QTabWidget, QFrame, QScrollArea
)
from PyQt5.QtCore import QObject, QThread, pyqtSignal, Qt

# --- 로깅 설정 ---
log_format = '%(asctime)s - %(levelname)s - %(message)s'
logging.basicConfig(level=logging.INFO, format=log_format)

# --- 설정 (Constants) ---
GPT_API_KEY = os.environ.get("OPENAI_API_KEY")
if GPT_API_KEY:
    openai.api_key = GPT_API_KEY

GPT_MODEL = "gpt-4.1-mini"
GPT_MAX_TOKENS = 3000
GPT_SYSTEM_PROMPT = """너는 견적서 이미지에서 인력 정보를 추출하여 CSV 형식으로 변환하는 전문가야.
'성명', '생년월일', '제안단가' 컬럼은 필수로 추출해줘.
그 외 '역할(L1)', '기술등급(L2)', '소속사' 등의 정보가 있다면 함께 포함해줘.
생년월일은 반드시 'YYYYMMDD' 숫자 8자리 형태로 통일해줘. (예: 19900101)
제안단가는 숫자 외의 문자는 모두 제거하고 숫자만 남겨줘."""

plt.rc('font', family='Malgun Gothic')
plt.rcParams['axes.unicode_minus'] = False

# --- 데이터 처리 로직 ---
def calculate_statistics(df):
    if df.empty or '제안단가' not in df or df['제안단가'].dropna().empty:
        return np.nan, np.nan, np.nan
    avg = df['제안단가'].mean()
    median = df['제안단가'].median()
    trimmed = df['제안단가'].sort_values()
    trim = int(len(trimmed) * 0.1)
    trimmed_avg = trimmed.iloc[trim:len(trimmed) - trim].mean() if len(trimmed) > 2 * trim else avg
    return avg, median, trimmed_avg

# ✅ (수정) 8자리 숫자 날짜를 처리하도록 함수 강화
def clean_dataframe(df):
    logging.info("데이터프레임 정제 시작...")
    if '제안단가' in df.columns:
        df['제안단가'] = pd.to_numeric(df['제안단가'].astype(str).str.replace(r'\D', '', regex=True), errors='coerce')
    
    if '생년월일' in df.columns:
        df['생년월일'] = df['생년월일'].astype(str).str.strip().str.split('.').str[0]

    # '투입시작일', '투입종료일'을 YYYYMMDD 숫자 형식에서 날짜 객체로 변환
    if '투입시작일' in df.columns:
        df['투입시작일'] = pd.to_datetime(df['투입시작일'], format='%Y%m%d', errors='coerce')
    if '투입종료일' in df.columns:
        df['투입종료일'] = pd.to_datetime(df['투입종료일'], format='%Y%m%d', errors='coerce')

    logging.info("데이터프레임 정제 완료.")
    return df


# --- PyQt5 스레딩을 위한 Worker ---
class GptWorker(QObject):
    finished = pyqtSignal()
    result = pyqtSignal(pd.DataFrame)
    error = pyqtSignal(str)

    def __init__(self, image_data):
        super().__init__()
        self.image_data = image_data

    def run(self):
        try:
            if not GPT_API_KEY:
                self.error.emit("OpenAI API 키가 설정되지 않았습니다.")
                return

            logging.info("GPT API 요청 시작...")
            image_base64 = base64.b64encode(self.image_data).decode('utf-8')
            response = openai.chat.completions.create(
                model=GPT_MODEL,
                messages=[
                    {"role": "system", "content": GPT_SYSTEM_PROMPT},
                    {"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_base64}"}}
                    ]}
                ],
                max_tokens=GPT_MAX_TOKENS,
            )
            content = response.choices[0].message.content
            logging.info(f"--- GPT OCR 결과 (원본) ---\n{content}\n--------------------------")

            if '```csv' in content:
                content = content.split('```csv')[1].split('```')[0].strip()

            if content:
                df = self.gpt_csv_to_df(content)
                if df is not None:
                    self.result.emit(df)
        except Exception as e:
            logging.error(f"GPT API 요청 중 오류: {e}")
            self.error.emit(f"GPT API 요청 중 오류 발생: {e}")
        finally:
            self.finished.emit()

    def gpt_csv_to_df(self, text):
        from io import StringIO
        try:
            df = pd.read_csv(StringIO(text), dtype={'생년월일': str})
            required_cols = ['성명', '생년월일', '제안단가']
            if not all(col in df.columns for col in required_cols):
                missing = [col for col in required_cols if col not in df.columns]
                self.error.emit(f"이미지에서 필수 정보({', '.join(missing)})를 추출하지 못했습니다.")
                return None
            
            df = clean_dataframe(df)
            return df.dropna(subset=required_cols)
        except Exception as e:
            logging.error(f"CSV 파싱 중 오류: {e}")
            self.error.emit(f"CSV 파싱 오류: {e}")
            return None


# --- 메인 윈도우 ---
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.raw_df = None
        self.setWindowTitle("GPT 견적서 단가 분석기 v2.0 (PyQt5)")
        self.setGeometry(100, 100, 1200, 850)
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.main_layout = QVBoxLayout(self.central_widget)
        self.init_ui()

    def init_ui(self):
        # ====== 고정 헤더(버튼/필터/수동조회) ======
        header_widget = QWidget()
        header_layout = QVBoxLayout(header_widget)
        header_layout.setContentsMargins(8, 8, 8, 8)
        header_layout.setSpacing(8)

        # (1) 첫 줄: 버튼들
        btn_layout = QHBoxLayout()
        btn_layout.setContentsMargins(0, 0, 0, 0)
        self.load_btn = QPushButton("📂 엑셀 DB 불러오기")
        self.load_btn.clicked.connect(self.load_file)
        self.paste_btn = QPushButton("📋 이미지로 단가 적정성 조회")
        self.paste_btn.clicked.connect(self.lookup_with_image)
        self.loading_label = QLabel("")
        self.loading_label.setStyleSheet("color: red;")
        btn_layout.addWidget(self.load_btn)
        btn_layout.addWidget(self.paste_btn)
        btn_layout.addWidget(self.loading_label)
        btn_layout.addStretch(1)  # 오른쪽 여백만 밀기
        header_layout.addLayout(btn_layout)

        # (2) 둘째 줄: 시장분석 필터
        filter_layout = QHBoxLayout()
        filter_layout.setContentsMargins(0, 0, 0, 0)
        filter_layout.addWidget(QLabel("시장 분석 필터:"))
        self.company_combo = self.create_combo("소속사")
        self.industry_combo = self.create_combo("산업분야")
        self.role_combo = self.create_combo("역할")
        self.tech_combo = self.create_combo("기술등급")
        self.role_combo.currentTextChanged.connect(self.update_role_tech)
        self.analyze_btn = QPushButton("📈 시장 분석")
        self.analyze_btn.clicked.connect(self.analyze)

        for label, combo in [("소속사:", self.company_combo),
                             ("산업분야:", self.industry_combo),
                             ("역할:", self.role_combo),
                             ("기술등급:", self.tech_combo)]:
            filter_layout.addWidget(QLabel(label))
            filter_layout.addWidget(combo)

        filter_layout.addStretch(1)
        filter_layout.addWidget(self.analyze_btn)
        header_layout.addLayout(filter_layout)

        # (3) 셋째 줄: 수동 조회
        search_layout = QHBoxLayout()
        search_layout.setContentsMargins(0, 0, 0, 0)
        search_layout.addWidget(QLabel("수동 인력 조회:"))
        self.name_entry = QLineEdit()
        self.name_entry.setPlaceholderText("DB에서 조회할 성명을 쉼표(,)로 구분하여 입력")
        self.lookup_btn = QPushButton("🧑‍💻 단가 이력 조회")
        self.lookup_btn.clicked.connect(self.lookup_multiple_people_manual)
        search_layout.addWidget(self.name_entry)
        search_layout.addWidget(self.lookup_btn)
        header_layout.addLayout(search_layout)

        # 헤더를 메인 레이아웃에 고정 배치
        self.main_layout.addWidget(header_widget, stretch=0)

        # ====== 결과 영역(스크롤 가능) ======
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)

        self.result_container = QWidget()
        self.result_layout = QVBoxLayout(self.result_container)
        self.result_layout.setContentsMargins(8, 8, 8, 8)
        self.result_layout.setSpacing(10)

        self.scroll_area.setWidget(self.result_container)
        self.main_layout.addWidget(self.scroll_area, stretch=1)

        # 초기 메시지
        self.show_initial_message()

    def create_combo(self, name):
        combo = QComboBox()
        combo.addItem("전체")
        combo.setMinimumWidth(180)     # 화면에 보일 최소 폭
        combo.setMaximumWidth(200)     # 너무 길어져서 UI 깨지는 것 방지
        combo.setToolTipDuration(3000) # 툴팁 3초 표시

        # 항목 길이에 따라 툴팁 자동 설정
        combo.currentTextChanged.connect(lambda text: combo.setToolTip(text))

        # 드롭다운 펼쳤을 때는 더 넓게 보이도록
        combo.view().setMinimumWidth(250)

        return combo

    def show_initial_message(self):
        self.clear_result_frame()
        initial_label = QLabel("먼저 '엑셀 DB 불러오기'로 기준 데이터를 로드하세요.")
        initial_label.setAlignment(Qt.AlignCenter)
        initial_label.setStyleSheet("font-size: 16px;")
        self.result_layout.addWidget(initial_label)

    def clear_result_frame(self):
        while self.result_layout.count():
            child = self.result_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

    # ✅ (수정) 파일 로드 시 날짜 컬럼을 문자열로 강제 지정
    def load_file(self):
        f_path, _ = QFileDialog.getOpenFileName(self, "엑셀 DB 파일 열기", "", "Excel/CSV Files (*.xlsx *.xls *.csv)")
        if not f_path: return
        try:
            logging.info(f"{f_path} 파일 로드 시작...")
            dtype_map = {'생년월일': str, '투입시작일': str, '투입종료일': str, '제안단가': str}
            if f_path.endswith('.csv'):
                self.raw_df = pd.read_csv(f_path, dtype=dtype_map)
            else:
                self.raw_df = pd.read_excel(f_path, dtype=dtype_map)
            
            self.raw_df = clean_dataframe(self.raw_df)
            
            self.update_filter_options()
            QMessageBox.information(self, "로드 완료", f"기준 DB 로드 완료 ({len(self.raw_df)}개 데이터)")
            self.clear_result_frame()
            initial_label = QLabel("기준 DB가 로드되었습니다. 이미지로 단가 조회를 시작하세요.")
            initial_label.setAlignment(Qt.AlignCenter)
            initial_label.setStyleSheet("font-size: 16px;")
            self.result_layout.addWidget(initial_label)
            logging.info(f"DB 로드 및 정제 완료. 상위 5개 데이터:\n{self.raw_df[['성명', '생년월일', '투입시작일', '제안단가']].head().to_string()}")

        except Exception as e:
            logging.error(f"파일 로드 실패: {e}")
            QMessageBox.critical(self, "로드 실패", f"파일을 로드하는 중 오류가 발생했습니다: {e}")

    def lookup_with_image(self):
        if self.raw_df is None:
            QMessageBox.warning(self, "DB 없음", "먼저 '엑셀 DB 불러오기'를 실행해주세요.")
            return

        logging.info("클립보드 이미지로 조회 시작.")
        image = ImageGrab.grabclipboard()
        if image is None:
            QMessageBox.warning(self, "이미지 없음", "클립보드에 이미지가 없습니다.")
            return
        
        output = io.BytesIO()
        image.save(output, format='PNG')
        image_data = output.getvalue()
        
        self.loading_label.setText("이미지 분석 중...")
        self.paste_btn.setEnabled(False)
        
        self.thread = QThread()
        self.worker = GptWorker(image_data)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.result.connect(self.handle_ocr_lookup_result)
        self.worker.error.connect(self.on_gpt_error)
        self.worker.finished.connect(lambda: self.paste_btn.setEnabled(True))
        self.worker.finished.connect(lambda: self.loading_label.setText(""))
        self.worker.finished.connect(self.thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.start()

    def on_gpt_error(self, err_msg):
        QMessageBox.critical(self, "분석 오류", err_msg)

    def handle_ocr_lookup_result(self, ocr_df):
        logging.info(f"OCR 결과 수신. DB에서 데이터 조회 및 분석 시작...")
        self.clear_result_frame()

        tab_widget = QTabWidget()
        self.result_layout.addWidget(tab_widget)
        
        summary_text_edit = QTextEdit()
        summary_text_edit.setReadOnly(True)
        summary_text_edit.setFontFamily("Courier New")
        tab_widget.addTab(summary_text_edit, "📊 종합 비교")

        summary_data = []
        header = f"{'이름':<10}{'새 제안단가':>15}{'과거이력평균':>18}{'시장평균(동급)':>20}{'시장평균대비':>22}\n"
        header += "="*85 + "\n"
        summary_data.append(header)

        for _, ocr_person in ocr_df.iterrows():
            name = ocr_person['성명']
            dob = ocr_person['생년월일']
            new_price = ocr_person['제안단가']
            logging.info(f"OCR로 추출한 새 제안 정보: 이름='{name}', 생년월일='{dob}', 새 제안단가={new_price}")

            person_history_df = self.raw_df[(self.raw_df['성명'] == name) & (self.raw_df['생년월일'] == dob)].copy()

            if person_history_df.empty:
                logging.warning(f"DB에서 '{name}'({dob})님 정보를 찾지 못함.")
                summary_data.append(f"❌ '{name}'님의 정보를 DB에서 찾을 수 없습니다.\n")
                continue
            
            logging.info(f"DB에서 '{name}'({dob})님의 이력을 찾았습니다. 계산에 사용될 데이터:\n{person_history_df[['성명', '생년월일', '제안단가']].to_string()}")
            
            person_history_df.sort_values('투입시작일', inplace=True)
            
            historical_avg = person_history_df['제안단가'].mean()
            latest_history = person_history_df.iloc[-1]
            role, tech = latest_history.get('역할(L1)'), latest_history.get('기술등급(L2)')
            
            market_avg = np.nan
            if pd.notna(role) and pd.notna(tech):
                market_df = self.raw_df[(self.raw_df['역할(L1)'] == role) & (self.raw_df['기술등급(L2)'] == tech) & (self.raw_df['성명'] != name)]
                _, _, market_avg = calculate_statistics(market_df)
            
            diff_str = "N/A"
            if pd.notna(new_price) and pd.notna(market_avg) and market_avg > 0:
                diff_pct = ((new_price - market_avg) / market_avg) * 100
                diff_str = f"{diff_pct:+.1f}%"
                if diff_pct > 10: diff_str += " (🔼 높음)"
                elif diff_pct < -10: diff_str += " (🔽 낮음)"
            
            summary_data.append(
                f"{name:<8}"
                f"{int(new_price):>15,} 원"
                f"{int(historical_avg):>18,} 원"
                f"{int(market_avg) if pd.notna(market_avg) else 'N/A':>20,}"
                f"{diff_str:>26}"
            )
            
            self.create_individual_tab(tab_widget, name, person_history_df, new_price)
        
        summary_text_edit.setText("\n".join(summary_data))
    
    def update_filter_options(self):
        if self.raw_df is None: return
        for combo, col in [(self.company_combo, '소속사'), (self.industry_combo, '산업분야'), (self.role_combo, '역할(L1)'), (self.tech_combo, '기술등급(L2)')]:
            combo.blockSignals(True)
            current_text = combo.currentText()
            combo.clear()
            combo.addItem("전체")
            if col in self.raw_df.columns:
                values = sorted(self.raw_df[col].dropna().unique().tolist())
                combo.addItems(values)
            index = combo.findText(current_text)
            if index != -1: combo.setCurrentIndex(index)
            combo.blockSignals(False)
        self.update_role_tech()

    def update_role_tech(self):
        self.tech_combo.blockSignals(True)
        current_tech = self.tech_combo.currentText()
        self.tech_combo.clear()
        self.tech_combo.addItem("전체")
        role = self.role_combo.currentText()
        if role != "전체" and self.raw_df is not None:
            tech_options = sorted(self.raw_df[self.raw_df['역할(L1)'] == role]['기술등급(L2)'].dropna().unique())
            self.tech_combo.addItems(tech_options)
        index = self.tech_combo.findText(current_tech)
        self.tech_combo.setCurrentIndex(index if index != -1 else 0)
        self.tech_combo.blockSignals(False)
    
    def analyze(self):
        if self.raw_df is None:
            QMessageBox.warning(self, "DB 없음", "먼저 '엑셀 DB 불러오기'를 실행해주세요.")
            return
        df = self.raw_df.copy()
        filters_applied = []
        if self.company_combo.currentText() != "전체":
            df = df[df['소속사'] == self.company_combo.currentText()]
            filters_applied.append(f"소속사: {self.company_combo.currentText()}")
        if self.industry_combo.currentText() != "전체":
            df = df[df['산업분야'] == self.industry_combo.currentText()]
            filters_applied.append(f"산업: {self.industry_combo.currentText()}")
        if self.role_combo.currentText() != "전체":
            df = df[df['역할(L1)'] == self.role_combo.currentText()]
            filters_applied.append(f"역할: {self.role_combo.currentText()}")
        if self.tech_combo.currentText() != "전체":
            df = df[df['기술등급(L2)'] == self.tech_combo.currentText()]
            filters_applied.append(f"기술: {self.tech_combo.currentText()}")

        if df.empty:
            QMessageBox.information(self, "정보 없음", "선택하신 조건에 맞는 데이터가 없습니다.")
            return

        self.clear_result_frame()
        avg, median, trimmed = calculate_statistics(df)
        fig, ax = plt.subplots()
        labels = ['평균', '중앙값', 'Trimmed 평균']
        values = [avg, median, trimmed]
        bars = ax.bar(labels, [v / 10000 for v in values], color=['#3498db', '#2ecc71', '#e74c3c'])
        title = "조건별 단가 분석 (만원)"
        if filters_applied:
            title += f"\n({', '.join(filters_applied)})"
        ax.set_title(title)
        ax.set_ylabel("단가 (만원)")
        ax.bar_label(bars, fmt='{:,.0f}')
        canvas = FigureCanvas(fig)
        self.result_layout.addWidget(canvas)
        plt.close(fig)

    def lookup_multiple_people_manual(self):
        if self.raw_df is None:
            QMessageBox.warning(self, "DB 없음", "먼저 '엑셀 DB 불러오기'를 실행해주세요.")
            return
        names_input = self.name_entry.text().strip()
        if not names_input:
            QMessageBox.warning(self, "입력 오류", "조회할 성명을 쉼표(,)로 구분하여 입력해주세요.")
            return

        names_to_lookup = [name.strip() for name in names_input.split(',')]
        self.clear_result_frame()

        tab_widget = QTabWidget()
        self.result_layout.addWidget(tab_widget)
        
        for name in names_to_lookup:
            person_df = self.raw_df[self.raw_df['성명'] == name]
            if person_df.empty:
                QMessageBox.warning(self, "조회 실패", f"'{name}'님의 정보를 DB에서 찾을 수 없습니다.")
                continue
            
            birth_dates = person_df['생년월일'].dropna().unique().astype(str)
            if len(birth_dates) > 1:
                choice, ok = QInputDialog.getItem(self, "동명이인 확인", f"'{name}'의 생년월일이 여러 개입니다:", birth_dates, 0, False)
                if ok and choice:
                    person_df = person_df[person_df['생년월일'] == choice]
                else: continue
            
            self.create_individual_tab(tab_widget, name, person_df)

    def create_individual_tab(self, tab_widget, name, person_history_df, new_price=None):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        fig, ax = plt.subplots()
        ax.plot(person_history_df['투입시작일'], person_history_df['제안단가']/10000, marker='o', label='과거 단가 이력 (만원)')
        
        if new_price is not None:
            ax.axhline(new_price/10000, color='red', linestyle='--', label=f'새 제안단가 ({new_price/10000:,.0f}만원)')

        ax.set_title(f"{name} - 단가 이력 분석")
        ax.set_ylabel("단가 (만원)")
        if not person_history_df['투입시작일'].dropna().empty:
            ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter('%y/%m/%d'))
            fig.autofmt_xdate()
        
        ax.yaxis.set_major_formatter(plt.matplotlib.ticker.FuncFormatter(lambda x, p: f'{int(x):,}'))
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.6)
        
        canvas = FigureCanvas(fig)
        layout.addWidget(canvas)
        plt.close(fig)

        history_text = QTextEdit()
        history_text.setReadOnly(True)
        recent = person_history_df.sort_values('투입시작일', ascending=False).head(10)
        history_lines = ["<b>과거 계약 내역 (최신순)</b>"]
        for _, r in recent.iterrows():
            start_date = pd.to_datetime(r['투입시작일']).strftime('%Y/%m/%d') if pd.notna(r['투입시작일']) else 'N/A'
            end_date = pd.to_datetime(r['투입종료일']).strftime('%Y/%m/%d') if pd.notna(r['투입종료일']) else 'N/A'
            price = f"{int(r['제안단가']):,}" if pd.notna(r['제안단가']) else 'N/A'
            entry_text = f"🗓️ {start_date} ~ {end_date} | 🏢 {r.get('소속사','-')} | 💼 {r.get('역할(L1)','-')} ({r.get('기술등급(L2)','-')}) | 💰 {price}원"
            history_lines.append(entry_text)
        history_text.setHtml("<br>".join(history_lines))
        layout.addWidget(history_text)

        tab_widget.addTab(tab, name)


if __name__ == '__main__':
    app = QApplication(sys.argv)
    main_win = MainWindow()
    main_win.show()
    sys.exit(app.exec_())
