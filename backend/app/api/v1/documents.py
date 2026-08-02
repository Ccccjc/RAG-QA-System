"""
文档管理 API
"""
from fastapi import APIRouter, Depends, UploadFile, File, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_db, create_document_service
from app.core.security import get_current_user
from app.schemas.document import DocumentResponse, DocumentListResponse
from app.schemas.common import BaseResponse, DataResponse

router = APIRouter()


@router.post("/upload", response_model=DataResponse[DocumentResponse])
async def upload_document(
    file: UploadFile = File(..., description="上传的文件（支持 PDF、TXT、DOCX、MD）"),
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user)
):
    """
    上传文档

    - 支持 PDF、TXT、DOCX、Markdown 格式
    - 文件会被自动解析、切分、向量化
    """
    document_service = create_document_service(db)
    document = await document_service.upload(file)
    return DataResponse(
        data=DocumentResponse.model_validate(document),
        message="文档上传成功"
    )


@router.get("", response_model=DataResponse[DocumentListResponse])
async def get_documents(
    skip: int = Query(0, ge=0, description="跳过数量"),
    limit: int = Query(100, ge=1, le=100, description="返回数量"),
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user)
):
    """获取文档列表"""
    document_service = create_document_service(db)
    documents, total = await document_service.get_documents(skip, limit)
    return DataResponse(
        data=DocumentListResponse(
            documents=[DocumentResponse.model_validate(d) for d in documents],
            total=total
        )
    )


@router.get("/{doc_id}", response_model=DataResponse[DocumentResponse])
async def get_document(
    doc_id: int,
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user)
):
    """获取文档详情"""
    document_service = create_document_service(db)
    document = await document_service.get_document(doc_id)
    return DataResponse(data=DocumentResponse.model_validate(document))


@router.delete("/{doc_id}", response_model=BaseResponse)
async def delete_document(
    doc_id: int,
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user)
):
    """
    删除文档

    - 同时删除向量数据
    - 同时删除原始文件
    """
    document_service = create_document_service(db)
    success = await document_service.delete_document(doc_id)
    if not success:
        raise HTTPException(status_code=404, detail="文档不存在")
    return BaseResponse(message="文档删除成功")
