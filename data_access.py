import pandas as pd
from pathlib import Path

COLS = {'window_dates': {'WindowID': 'Window', 'TrainStart': 'Train Start', 'TrainEnd': 'Train End / Test Start', 'TestEnd': 'Test End'}, 'users': {'UserID': 'UserID', 'WindowID': 'WindowID', 'Split': 'Split', 'City': 'City', 'State': 'State', 'Country': 'Country'}, 'test_users': {'UserID': 'UserID', 'WindowID': 'WindowID'}, 'user_history': {'UserID': 'UserID', 'WindowID': 'WindowID', 'Split': 'Split', 'Sequence': 'Sequence', 'JobTitle': 'JobTitle'}, 'jobs': {'JobID': 'JobID', 'WindowID': 'WindowID', 'Title': 'Title', 'Description': 'Description', 'Requirements': 'Requirements', 'City': 'City', 'State': 'State', 'Country': 'Country', 'Zip5': 'Zip5', 'StartDate': 'StartDate', 'EndDate': 'EndDate'}, 'apps': {'UserID': 'UserID', 'WindowID': 'WindowID', 'Split': 'Split', 'JobID': 'JobID', 'ApplicationDate': 'ApplicationDate'}}

class CareerBuilderData:
    """
    Unified Data Access Layer cho CareerBuilder Job Recommendation Challenge.
    Đọc dữ liệu đã làm sạch (processed/*.parquet) và cung cấp API theo window/split.
    """

    def __init__(self, processed_dir, cols=COLS):
        self.processed_dir = Path(processed_dir)
        self.cols = cols
        self._load_all()

    def _load_all(self):
        self.window_dates = pd.read_parquet(self.processed_dir / 'window_dates.parquet')
        self.users        = pd.read_parquet(self.processed_dir / 'users.parquet')
        self.user_history = pd.read_parquet(self.processed_dir / 'user_history.parquet')
        self.jobs         = pd.read_parquet(self.processed_dir / 'jobs.parquet')
        self.apps         = pd.read_parquet(self.processed_dir / 'apps.parquet')
        # [TỐI ƯU HIỆU NĂNG - MỚI] Xây index groupby cho user_history 1 LẦN DUY NHẤT khi load data
        self._build_user_history_index()

    def _build_user_history_index(self):
        c = self.cols['user_history']
        sorted_hist = self.user_history.sort_values(c['Sequence'])

        self._user_history_by_user_window = dict(tuple(
            sorted_hist.groupby([c['UserID'], c['WindowID']])
        ))
        self._empty_user_history = self.user_history.iloc[0:0]

    def get_window_dates(self, window_id):
        c = self.cols['window_dates']
        row = self.window_dates[self.window_dates[c['WindowID']] == window_id]
        if row.empty:
            raise ValueError(f'Không tìm thấy WindowID={window_id}')
        return row.iloc[0].to_dict()

    def get_users(self, window_id, split=None):
        c = self.cols['users']
        df = self.users[self.users[c['WindowID']] == window_id]
        if split is not None:
            df = df[df[c['Split']] == split]
        return df.copy()

    def get_user_history(self, user_id, window_id=None, split=None):
        """
        Lấy lịch sử làm việc của user.
        Luôn truyền window_id và split='Train' khi dùng trong pipeline để tránh data leakage.
        """
        c = self.cols['user_history']
        if window_id is not None:
            df = self._user_history_by_user_window.get((user_id, window_id), self._empty_user_history)
            # Đã sort sẵn theo Sequence lúc build index -> không cần sort_values() lại ở đây.
        else:
            df = self.user_history[self.user_history[c['UserID']] == user_id]
            df = df.sort_values(c['Sequence'])
        if split is not None:
            df = df[df[c['Split']] == split]
        return df.copy()

    def get_jobs(self, window_id, visible_during=None):
        """
        visible_during: tuple (start_dt, end_dt) — chỉ trả về job có
        StartDate <= end_dt AND EndDate >= start_dt (giao với khoảng thời gian này).
        """
        c = self.cols['jobs']
        df = self.jobs[self.jobs[c['WindowID']] == window_id]
        if visible_during is not None:
            t0, t1 = visible_during
            df = df[(df[c['StartDate']] <= t1) & (df[c['EndDate']] >= t0)]
        return df.copy()

    def get_applications(self, window_id, split=None, user_id=None):
        c = self.cols['apps']
        df = self.apps[self.apps[c['WindowID']] == window_id]
        if split is not None:
            df = df[df[c['Split']] == split]
        if user_id is not None:
            df = df[df[c['UserID']] == user_id]
        return df.copy()

    def get_ground_truth(self, window_id):
        """
        Trả về dict {UserID: set(JobID)} — job mà Test user THỰC SỰ đã ứng tuyển
        trong giai đoạn Test. Dùng làm ground truth để tính Precision@K / nDCG@K.
        """
        c = self.cols['apps']
        test_apps = self.get_applications(window_id, split='Test')
        return test_apps.groupby(c['UserID'])[c['JobID']].apply(set).to_dict()

    def get_jobs_visible_in_test(self, window_id):
        """Trả về job còn hiển thị (StartDate/EndDate giao với) giai đoạn Test."""
        wd = self.get_window_dates(window_id)
        c_wd = self.cols['window_dates']
        test_start = wd[c_wd['TrainEnd']]   # TrainEnd = TestStart trong dataset này
        test_end   = wd[c_wd['TestEnd']]
        return self.get_jobs(window_id, visible_during=(test_start, test_end))

    # [MỚI - bổ sung để đồng bộ với cách tính cold-start ở mục 3.6]
    def get_test_users(self, window_id, official_test_users_df=None):
        """
        Trả về danh sách UserID của Test user, hợp nhất từ 2 nguồn:
        users.tsv (Split==Test) và test_users.tsv chính thức (nếu truyền vào).
        Giữ đúng logic cold-start đã dùng ở mục 3.6 để dùng lại nhất quán ở các tuần sau.
        """
        split_users = set(self.get_users(window_id, split='Test')[self.cols['users']['UserID']])
        if official_test_users_df is not None:
            c_tu = self.cols.get('test_users', {'UserID': 'UserID', 'WindowID': 'WindowID'})
            official = official_test_users_df[official_test_users_df[c_tu['WindowID']] == window_id]
            split_users |= set(official[c_tu['UserID']])
        return split_users
