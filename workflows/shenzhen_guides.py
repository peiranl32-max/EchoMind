"""Official source cards kept separate from the simulated hospital corpus."""

import logging

from workflows.hospital_navigation import HospitalGuideSearch


_LOG = logging.getLogger(__name__)

OFFICIAL_GUIDES = {
    "schedule": {
        "id": "schedule",
        "title": "深圳市中医院出诊查询",
        "text": "按科室或医师关键词查询出诊安排。院方页面覆盖今天及未来七天，具体出诊以就诊当天为准。",
        "href": "https://www.szszyy.cn/VisitEnquiries/index.aspx",
    },
    "booking": {
        "id": "booking",
        "title": "深圳市中医院预约挂号",
        "text": "在医院官网预约挂号页获取官方微信公众号入口。微信关注医院公众号，进入「智慧医院」，选择院区并按官方页面提示挂号。",
        "href": "https://www.szszyy.cn/HospitalRegister/index.aspx",
    },
}


class ShenzhenGuides(HospitalGuideSearch):
    COLLECTION_NAME = "echomind_shenzhen_tcm_public_guides_v1"
    COLLECTION_DESCRIPTION = "Shenzhen TCM hospital public administrative guides"
    MANAGED_COLLECTION = None

    @staticmethod
    def seed_documents():
        return [{"title": guide["title"], "content": guide["text"]} for guide in OFFICIAL_GUIDES.values()]

    def card(self, topic):
        guide = OFFICIAL_GUIDES[topic]
        try:
            matches = self.knowledge_base.search(guide["title"], top_k=len(OFFICIAL_GUIDES))
            if any(item.get("title") == guide["title"] and item.get("content") == guide["text"] for item in matches):
                return guide, "chromadb"
        except Exception as exc:
            _LOG.info("Public hospital guide search unavailable (%s)", type(exc).__name__)
        return guide, "official_source_card"
