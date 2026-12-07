
import asyncio 
from sqlalchemy.ext.asyncio import create_async_engine
from app.config import settings
from app.db.connection import Base 

# every model so all tables regsiter on Base.metadata

from app.models.userauth import User, VerificationToken, PersonalProfile
from app.models.portfolio_auth import PortfolioInfo, Assets, PortfolioSources
from app.models.nse import MarketInstruments, NSEPriceCandles, MarketBreadth
from app.models.indicator import IndicatorValues, IndicatorSignal, SuitabilityScores


async def main():
    engine = create_async_engine(settings.DATABASE_URL)
    async with engine.begin() as conn :
        await conn.run_sync(Base.metadata.create_all)
    await engine.dispose()
    print("created:" , sorted(Base.metadata.tables))

asyncio.run(main())

