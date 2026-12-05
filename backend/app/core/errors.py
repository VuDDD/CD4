"""Lỗi nghiệp vụ. Tầng service ném các lỗi này, tầng API chuyển thành JSON {"detail": ...}."""


class DomainError(Exception):
    status_code = 400

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class BadRequestError(DomainError):
    status_code = 400


class NotFoundError(DomainError):
    status_code = 404


class ConflictError(DomainError):
    status_code = 409


class PayloadTooLargeError(DomainError):
    status_code = 413


class UnsupportedMediaError(DomainError):
    status_code = 415


class InferenceError(DomainError):
    """Mô hình chạy lỗi hoặc trả kết quả không hợp lệ."""

    status_code = 500


class AIUnavailableError(DomainError):
    """ai_core / checkpoint chưa sẵn sàng. Không bao giờ trả dữ liệu giả thay thế."""

    status_code = 503
