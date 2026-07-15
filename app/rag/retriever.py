"""
混合检索器：BM25 + Dense + RRF 融合
"""
from typing import List, Tuple
from collections import defaultdict
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from app.config import settings
from app.utils.logger import app_logger


class HybridRetriever:
    """
    混合检索器

    结合：
    - BM25 (关键词匹配)
    - Dense (语义相似度)
    - RRF (倒数排名融合)
    """

    def __init__(
            self,
            vectorstore: Chroma,
            documents: List[Document],
            k: int = 5,
            bm25_weight: float = 0.5,
            dense_weight: float = 0.5,
            use_cache: bool = True
    ):
        self.vectorstore = vectorstore
        self.documents = documents
        self.k = k
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.use_cache = use_cache
        self._cache = {}

        # 初始化 BM25
        self._init_bm25()

    def _init_bm25(self):
        """初始化 BM25 索引"""

        app_logger.info("🔍 初始化 BM25 索引...")

        # 创建 BM25 检索器
        self.bm25_retriever = BM25Retriever.from_documents(self.documents)
        self.bm25_retriever.k = self.k * 2

        app_logger.info("✅ BM25 索引初始化完成")

    def _bm25_search(self, query: str, k: int) -> List[Document]:
        """BM25 检索"""
        return self.bm25_retriever.invoke(query)[:k]

    def _dense_search(self, query: str, k: int) -> List[Tuple[Document, float]]:
        """Dense 检索（向量相似度）"""
        results = self.vectorstore.similarity_search_with_score(query, k=k)

        # Chroma 返回的是 (doc, distance)，需要转换为 (doc, similarity)
        similarity_results = [
            (doc, 1 / (1 + distance))
            for doc, distance in results
        ]

        return similarity_results

    def _rrf_fusion(
            self,
            bm25_results: List[Document],
            dense_results: List[Tuple[Document, float]],
            k: int = 60
    ) -> List[Document]:
        """
        倒数排名融合 (Reciprocal Rank Fusion)

        公式: RRF_score(d) = Σ 1/(k + rank_r(d))
        """

        scores = defaultdict(float)
        doc_map = {}

        # BM25 贡献
        for rank, doc in enumerate(bm25_results, 1):
            doc_id = hash(doc.page_content[:200])
            doc_map[doc_id] = doc
            scores[doc_id] += self.bm25_weight * (1 / (k + rank))

        # Dense 贡献
        for rank, (doc, score) in enumerate(dense_results, 1):
            doc_id = hash(doc.page_content[:200])
            doc_map[doc_id] = doc
            scores[doc_id] += self.dense_weight * (1 / (k + rank))

        # 排序
        sorted_docs = sorted(
            scores.items(),
            key=lambda x: x[1],
            reverse=True
        )

        return [doc_map[doc_id] for doc_id, _ in sorted_docs[:self.k]]

    def _single_retrieve(self, query: str) -> List[Document]:
        """
        单次检索

        流程:
        1. BM25 检索 top-k
        2. Dense 检索 top-k
        3. RRF 融合
        4. 返回融合后的 top-k
        """

        # ============ 1. BM25 检索 ============
        bm25_results = self._bm25_search(query, self.k * 2)

        app_logger.debug(f"🔍 BM25 检索到 {len(bm25_results)} 个候选")

        # ============ 2. Dense 检索 ============
        dense_results = self._dense_search(query, self.k * 2)

        app_logger.debug(f"🔍 Dense 检索到 {len(dense_results)} 个候选")

        # ============ 3. RRF 融合 ============
        fused_docs = self._rrf_fusion(bm25_results, dense_results)

        return fused_docs

    def retrieve(self, query: str, queries: List[str] = None) -> List[Document]:
        """
        混合检索

        Args:
            query: 主查询
            queries: 可选的查询变体（来自查询优化）

        Returns:
            检索结果列表
        """

        # 检查缓存
        if self.use_cache and query in self._cache:
            app_logger.info("命中缓存")
            return self._cache[query]

        # 如果提供了查询变体，合并结果
        if queries and len(queries) > 1:
            app_logger.info(f"使用 {len(queries)} 个查询变体进行检索")
            all_results = []

            for q in queries:
                results = self._single_retrieve(q)
                all_results.extend(results)

            # 对合并结果去重并重新排序
            unique_docs = {}
            for doc in all_results:
                doc_id = hash(doc.page_content[:200])
                if doc_id not in unique_docs:
                    unique_docs[doc_id] = doc

            final_results = list(unique_docs.values())[:self.k]

        else:
            # 单次检索
            final_results = self._single_retrieve(query)

        # 缓存结果
        if self.use_cache:
            self._cache[query] = final_results

        app_logger.info(f"✅ 混合检索完成，返回 {len(final_results)} 个结果")

        return final_results

    def clear_cache(self):
        """清除缓存"""
        self._cache = {}
        app_logger.info("🗑️ 检索缓存已清除")
