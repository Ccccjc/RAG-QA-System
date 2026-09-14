"""
文档管理 API
============
"""
from __future__ import annotations

from fastapi import APIRouter, File, Query, UploadFile

from app.api.deps import CurrentUserId, DocumentServiceDep
from app.schemas.common import BaseResponse, DataResponse
from app.schemas.document import DocumentListResponse, DocumentResponse

router = APIRouter()


@router.post("/upload", response_model=DataResponse[DocumentResponse])
async def upload_document(
    document_service: DocumentServiceDep,
    user_id: CurrentUserId,
    file: UploadFile = File(..., description="上传的文件（支持 PDF、TXT、DOCX、MD）"),
):
    """
    上传文档

    - 支持 PDF、TXT、DOCX、Markdown 格式
    - 文件会被自动解析、切分、向量化
    """
    document = await document_service.upload(file, user_id)
    return DataResponse(
        data=DocumentResponse.model_validate(document),
        message="文档上传成功",
    )


@router.get("", response_model=DataResponse[DocumentListResponse])
async def get_documents(
    document_service: DocumentServiceDep,
    user_id: CurrentUserId,
    skip: int = Query(0, ge=0, description="跳过数量"),
    limit: int = Query(100, ge=1, le=100, description="返回数量"),
):
    """获取文档列表"""
    documents, total = await document_service.get_documents(skip, limit, user_id)
    return DataResponse(
        data=DocumentListResponse(
            documents=[DocumentResponse.model_validate(d) for d in documents],
            total=total,
        )
    )


@router.get("/{doc_id}", response_model=DataResponse[DocumentResponse])
async def get_document(
    doc_id: int,
    document_service: DocumentServiceDep,
    user_id: CurrentUserId,
):
    """获取文档详情"""
    document = await document_service.get_document(doc_id, user_id)
    return DataResponse(data=DocumentResponse.model_validate(document))


@router.delete("/{doc_id}", response_model=BaseResponse)
async def delete_document(
    doc_id: int,
    document_service: DocumentServiceDep,
    user_id: CurrentUserId,
):
    """
    删除文档

    - 同时删除向量数据
    - 同时删除原始文件
    """
    await document_service.delete_document(doc_id, user_id)
    return BaseResponse(message="文档删除成功")
