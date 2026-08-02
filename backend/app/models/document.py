"""
文档数据模型
"""
from datetime import datetime
from sqlalchemy import Column, Integer, String, Text, DateTime, Boolean, JSON
from sqlalchemy.ext.declarative import declarative_base

Base = declarative_base()


class Document(Base):
    """文档模型"""
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, autoincrement=True)
    filename = Column(String(255), nullable=False, comment="文件名")
    file_path = Column(String(512), nullable=False, comment="文件存储路径")
    file_type = Column(String(50), nullable=False, comment="文件类型: pdf/txt/web")
    file_size = Column(Integer, default=0, comment="文件大小(字节)")
    chunk_count = Column(Integer, default=0, comment="切分块数量")
    vector_ids = Column(JSON, default=list, comment="向量ID列表")
    status = Column(String(20), default="processing", comment="状态: processing/completed/failed")
    error_message = Column(Text, nullable=True, comment="错误信息")
    doc_metadata = Column(JSON, default=dict, comment="文档元数据")  # 改名避免与 SQLAlchemy metadata 冲突
    created_at = Column(DateTime, default=datetime.utcnow, comment="创建时间")
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, comment="更新时间")
    is_deleted = Column(Boolean, default=False, comment="是否删除")

    def __repr__(self):
        return f"<Document(id={self.id}, filename={self.filename})>"
